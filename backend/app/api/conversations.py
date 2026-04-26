from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, or_, exists
from sqlalchemy.orm import Session

from app.dependencies import get_current_user, get_db
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import User
from app.schemas.conversation import ConversationCreate, ConversationPin, ConversationRead, ConversationUpdate

_MAX_PINS = 3

router = APIRouter()


def _get_owned_conversation(conv_id: int, current_user: User, db: Session) -> Conversation:
    conv = db.get(Conversation, conv_id)
    if conv is None or conv.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.get("", response_model=list[ConversationRead])
def list_conversations(
    skip: int = 0,
    limit: int = 20,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = db.execute(
        select(Conversation)
        .where(Conversation.user_id == current_user.id)
        .order_by(Conversation.is_pinned.desc(), Conversation.updated_at.desc())
        .offset(skip)
        .limit(limit)
    ).scalars().all()
    return rows


@router.get("/search", response_model=list[ConversationRead])
def search_conversations(
    q: str = Query(..., min_length=1),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pattern = f"%{q}%"
    rows = db.execute(
        select(Conversation)
        .where(
            Conversation.user_id == current_user.id,
            or_(
                Conversation.title.ilike(pattern),
                exists(
                    select(Message.id).where(
                        Message.conversation_id == Conversation.id,
                        Message.content.ilike(pattern),
                    )
                ),
            ),
        )
        .order_by(Conversation.updated_at.desc())
        .limit(20)
    ).scalars().all()
    return rows


@router.post("", response_model=ConversationRead, status_code=201)
def create_conversation(
    body: ConversationCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = Conversation(user_id=current_user.id, title=body.title)
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


@router.get("/{conv_id}", response_model=ConversationRead)
def get_conversation(
    conv_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return _get_owned_conversation(conv_id, current_user, db)


@router.put("/{conv_id}", response_model=ConversationRead)
def update_conversation(
    conv_id: int,
    body: ConversationUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = _get_owned_conversation(conv_id, current_user, db)
    conv.title = body.title
    db.commit()
    db.refresh(conv)
    return conv


@router.patch("/{conv_id}/pin", response_model=ConversationRead)
def pin_conversation(
    conv_id: int,
    body: ConversationPin,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = _get_owned_conversation(conv_id, current_user, db)

    if body.is_pinned and not conv.is_pinned:
        pinned_count = db.execute(
            select(Conversation)
            .where(Conversation.user_id == current_user.id, Conversation.is_pinned == True)
        ).scalars().all()
        if len(pinned_count) >= _MAX_PINS:
            raise HTTPException(
                status_code=400,
                detail=f"En fazla {_MAX_PINS} sohbet sabitleyebilirsiniz.",
            )
        conv.pinned_at = datetime.now(timezone.utc)

    if not body.is_pinned:
        conv.pinned_at = None

    conv.is_pinned = body.is_pinned
    db.commit()
    db.refresh(conv)
    return conv


@router.delete("/{conv_id}", status_code=204)
def delete_conversation(
    conv_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = _get_owned_conversation(conv_id, current_user, db)
    db.delete(conv)
    db.commit()
