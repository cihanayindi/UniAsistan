from typing import Optional

from pydantic import BaseModel

from app.models.feedback import FeedbackRating, FeedbackReason


class FeedbackCreate(BaseModel):
    rating: FeedbackRating
    reason: Optional[FeedbackReason] = None


class FeedbackRead(BaseModel):
    rating: Optional[FeedbackRating]
    reason: Optional[FeedbackReason]

    model_config = {"from_attributes": True}
