import json
from pathlib import Path
from typing import Optional

import firebase_admin
from firebase_admin import auth, credentials

from app.core.config import BASE_DIR, get_settings


class FirebaseConfigurationError(RuntimeError):
    """Raised when Firebase Admin SDK is not properly configured."""


def initialize_firebase() -> firebase_admin.App:
    """Initialize and return the singleton Firebase Admin app."""
    try:
        return firebase_admin.get_app()
    except ValueError:
        pass

    settings = get_settings()
    cred: Optional[credentials.Base] = None

    if settings.FIREBASE_CREDENTIALS_JSON.strip():
        try:
            service_account_info = json.loads(settings.FIREBASE_CREDENTIALS_JSON)
            cred = credentials.Certificate(service_account_info)
        except Exception as exc:
            raise FirebaseConfigurationError(
                "Invalid FIREBASE_CREDENTIALS_JSON configuration."
            ) from exc
    elif settings.FIREBASE_CREDENTIALS_PATH.strip():
        cred_path = Path(settings.FIREBASE_CREDENTIALS_PATH)
        if not cred_path.is_absolute():
            cred_path = (BASE_DIR / cred_path).resolve()
        if not cred_path.is_file():
            raise FirebaseConfigurationError(
                f"Firebase service account file not found at '{cred_path}'. "
                "Configure FIREBASE_CREDENTIALS_PATH or FIREBASE_CREDENTIALS_JSON in Backend/.env."
            )
        cred = credentials.Certificate(str(cred_path))

    options = {}
    if settings.FIREBASE_PROJECT_ID.strip():
        options["projectId"] = settings.FIREBASE_PROJECT_ID.strip()

    if cred is not None:
        return firebase_admin.initialize_app(cred, options or None)

    if options:
        return firebase_admin.initialize_app(options=options)

    raise FirebaseConfigurationError(
        "Firebase Admin SDK is not configured. Set FIREBASE_CREDENTIALS_PATH, "
        "FIREBASE_CREDENTIALS_JSON, or FIREBASE_PROJECT_ID in Backend/.env."
    )


def verify_id_token(id_token: str) -> dict:
    """Verify a Firebase ID token and return its decoded claims."""
    app = initialize_firebase()
    return auth.verify_id_token(id_token, app=app, check_revoked=False)
