from datetime import datetime

from pydantic import BaseModel

from app.models.message import MessageRole


class MessageCreate(BaseModel):
    content: str
    unit_filter: str | None = None
    bypass_cache: bool = False


class MessageRead(BaseModel):
    id: int
    conversation_id: int
    role: MessageRole
    content: str
    sources: dict | None = None
    created_at: datetime

    model_config = {"from_attributes": True}
