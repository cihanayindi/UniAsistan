from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class ConversationCreate(BaseModel):
    title: str = "New Conversation"


class ConversationRead(BaseModel):
    id: int
    user_id: int
    title: str
    is_pinned: bool
    pinned_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ConversationUpdate(BaseModel):
    title: str


class ConversationPin(BaseModel):
    is_pinned: bool
