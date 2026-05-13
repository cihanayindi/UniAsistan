import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import rag as rag_service
from app.core.config import settings
from app.dependencies import get_current_user, get_db
from app.models.conversation import Conversation
from app.models.feedback import MessageFeedback
from app.models.message import Message, MessageRole
from app.models.user import User
from app.schemas.feedback import FeedbackCreate, FeedbackRead
from app.schemas.message import MessageCreate, MessageRead

router = APIRouter()


def _check_query_limit(user: User, db: Session) -> None:
    if settings.DEMO_QUERY_LIMIT == 0:
        return
    if settings.ADMIN_EMAIL and user.email == settings.ADMIN_EMAIL:
        return
    total = db.execute(
        select(func.count())
        .select_from(Message)
        .join(Conversation, Message.conversation_id == Conversation.id)
        .where(
            Conversation.user_id == user.id,
            Message.role == MessageRole.user,
        )
    ).scalar() or 0
    if total >= settings.DEMO_QUERY_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Demo sınırına ulaştınız ({settings.DEMO_QUERY_LIMIT} sorgu). Teşekkürler!",
        )


def _get_owned_conversation(conv_id: int, current_user: User, db: Session) -> Conversation:
    conv = db.get(Conversation, conv_id)
    if conv is None or conv.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.get("/{conv_id}/messages", response_model=list[MessageRead])
def list_messages(
    conv_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_conversation(conv_id, current_user, db)
    rows = db.execute(
        select(Message)
        .where(Message.conversation_id == conv_id)
        .order_by(Message.created_at.asc())
    ).scalars().all()
    return rows


@router.post("/{conv_id}/messages", response_model=list[MessageRead], status_code=201)
def create_message(
    conv_id: int,
    body: MessageCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_query_limit(current_user, db)
    conv = _get_owned_conversation(conv_id, current_user, db)

    user_msg = Message(
        conversation_id=conv_id,
        role=MessageRole.user,
        content=body.content,
        sources=None,
    )
    db.add(user_msg)

    result = rag_service.query(body.content, unit_filter=body.unit_filter)
    assistant_msg = Message(
        conversation_id=conv_id,
        role=MessageRole.assistant,
        content=result["answer"],
        sources=result["sources"],
    )
    db.add(assistant_msg)

    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user_msg)
    db.refresh(assistant_msg)
    return [user_msg, assistant_msg]


@router.post("/{conv_id}/messages/stream")
def create_message_stream(
    conv_id: int,
    body: MessageCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _check_query_limit(current_user, db)
    conv = _get_owned_conversation(conv_id, current_user, db)

    if body.bypass_cache:
        same_count = db.execute(
            select(func.count()).select_from(Message).where(
                Message.conversation_id == conv_id,
                Message.role == MessageRole.user,
                Message.content == body.content,
            )
        ).scalar() or 0
        if same_count >= 3:
            raise HTTPException(
                status_code=429,
                detail="Bu soru bu konuşmada en fazla 3 kez yeniden oluşturulabilir.",
            )

    user_msg = Message(
        conversation_id=conv_id,
        role=MessageRole.user,
        content=body.content,
        sources=None,
    )
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    sources, token_iter = rag_service.query_stream(
        body.content, unit_filter=body.unit_filter, bypass_cache=body.bypass_cache
    )

    _FALLBACK = (
        "Üzgünüm, şu anda bilgi tabanına erişilemiyor. Lütfen daha sonra tekrar deneyin."
    )
    _NO_CONTEXT = (
        "Bu konu hakkında güncel belgelerimde bilgi bulunamadı. "
        "Lütfen üniversitenin ilgili birimiyle iletişime geçin."
    )

    def event_stream():
        full_text = ""
        effective_sources = sources  # may be cleared on error

        if token_iter is None:
            # No context or retrieval error — stream fallback message
            msg = _NO_CONTEXT if sources is None else _FALLBACK
            yield f"data: {json.dumps({'token': msg})}\n\n"
            full_text = msg
        else:
            try:
                for token in token_iter:
                    full_text += token
                    yield f"data: {json.dumps({'token': token})}\n\n"
            except Exception as exc:
                import logging as _log
                _log.getLogger(__name__).error("LLM streaming error: %s", exc, exc_info=True)
                yield f"data: {json.dumps({'token': _FALLBACK})}\n\n"
                full_text = _FALLBACK
                effective_sources = None  # don't show sources alongside an error message

        # Persist assistant message
        assistant_msg = Message(
            conversation_id=conv_id,
            role=MessageRole.assistant,
            content=full_text,
            sources=effective_sources,
        )
        db.add(assistant_msg)
        conv.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(assistant_msg)

        yield f"data: {json.dumps({'done': True, 'message_id': assistant_msg.id, 'sources': effective_sources})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/{conv_id}/messages/{msg_id}/feedback", response_model=FeedbackRead)
def submit_feedback(
    conv_id: int,
    msg_id: int,
    body: FeedbackCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _get_owned_conversation(conv_id, current_user, db)

    msg = db.get(Message, msg_id)
    if msg is None or msg.conversation_id != conv_id:
        raise HTTPException(status_code=404, detail="Message not found")
    if msg.role != MessageRole.assistant:
        raise HTTPException(status_code=400, detail="Feedback can only be given to assistant messages")

    existing = db.execute(
        select(MessageFeedback).where(
            MessageFeedback.message_id == msg_id,
            MessageFeedback.user_id == current_user.id,
        )
    ).scalar_one_or_none()

    if existing:
        if existing.rating == body.rating:
            db.delete(existing)
            db.commit()
            return FeedbackRead(rating=None, reason=None)
        existing.rating = body.rating
        existing.reason = body.reason
        db.commit()
        db.refresh(existing)
        return existing

    feedback = MessageFeedback(
        message_id=msg_id,
        user_id=current_user.id,
        rating=body.rating,
        reason=body.reason,
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    return feedback
