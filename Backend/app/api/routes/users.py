from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.database.connection import get_db
from app.models.user import User
from app.schemas.user import UserProfileUpdate, UserRead

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("/me", response_model=UserRead)
def read_current_user(current_user: User = Depends(get_current_user)) -> User:
    """Return the currently authenticated user profile."""
    return current_user


@router.patch("/me", response_model=UserRead)
def update_current_user(
    payload: UserProfileUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> User:
    """Update allowed profile metadata for the authenticated user."""
    if payload.full_name is not None:
        cleaned_name = payload.full_name.strip()
        if cleaned_name:
            current_user.full_name = cleaned_name
            db.commit()
            db.refresh(current_user)
    return current_user
