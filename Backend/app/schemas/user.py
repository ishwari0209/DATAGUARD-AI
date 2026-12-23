from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class UserRead(BaseModel):
    """Public user profile returned to authenticated clients."""

    id: int
    firebase_uid: str
    full_name: str
    email: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class UserProfileUpdate(BaseModel):
    """Optional profile fields that may be updated safely."""

    full_name: Optional[str] = Field(default=None, min_length=1, max_length=255)
