from typing import Any, Dict, Optional

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from firebase_admin import auth as firebase_auth
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.firebase import FirebaseConfigurationError, verify_id_token
from app.database.connection import get_db
from app.models.user import User

bearer_scheme = HTTPBearer(auto_error=False)


def get_verified_firebase_claims(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Dict[str, Any]:
    """Extract and verify the Firebase Bearer ID token from Authorization header."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        decoded = verify_id_token(credentials.credentials)
    except FirebaseConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except firebase_auth.ExpiredIdTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session has expired. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except (
        firebase_auth.InvalidIdTokenError,
        firebase_auth.RevokedIdTokenError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unable to verify authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    uid = decoded.get("uid") or decoded.get("user_id") or decoded.get("sub")
    if not uid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token missing verified user identifier.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decoded


def get_current_user(
    claims: Dict[str, Any] = Depends(get_verified_firebase_claims),
    db: Session = Depends(get_db),
    x_user_name: Optional[str] = Header(default=None, alias="X-User-Name"),
) -> User:
    """Resolve or provision the authenticated User from verified Firebase claims."""
    firebase_uid: str = str(claims.get("uid") or claims.get("sub"))
    email: str = str(claims.get("email") or "").strip()
    token_name: str = str(claims.get("name") or "").strip()
    header_name: str = str(x_user_name or "").strip()[:255]
    resolved_name = token_name or header_name or (email.split("@")[0] if email else "User")

    user = db.query(User).filter(User.firebase_uid == firebase_uid).first()
    if user is None:
        user = User(
            firebase_uid=firebase_uid,
            full_name=resolved_name,
            email=email or f"{firebase_uid}@firebase.local",
        )
        db.add(user)
        try:
            db.commit()
            db.refresh(user)
        except IntegrityError:
            db.rollback()
            user = db.query(User).filter(User.firebase_uid == firebase_uid).first()
            if user is None:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to provision user record.",
                )
    else:
        updated = False
        if token_name and user.full_name != token_name:
            user.full_name = token_name
            updated = True
        elif header_name and (not user.full_name or user.full_name == (user.email.split("@")[0])):
            user.full_name = header_name
            updated = True
        if email and user.email != email:
            user.email = email
            updated = True
        if updated:
            try:
                db.commit()
                db.refresh(user)
            except Exception:
                db.rollback()
                raise

    return user
