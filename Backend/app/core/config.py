from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    APP_NAME: str = "DataGuard AI API"
    APP_ENV: str = "development"
    DEBUG: bool = False
    API_PREFIX: str = "/api"

    DATABASE_URL: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/dataguard_ai"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30
    DB_POOL_RECYCLE: int = 1800

    FIREBASE_CREDENTIALS_PATH: str = ""
    FIREBASE_CREDENTIALS_JSON: str = ""
    FIREBASE_PROJECT_ID: str = ""

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    MAX_UPLOAD_SIZE_MB: int = 25
    UPLOAD_DIR: str = str(BASE_DIR / "storage" / "uploads")
    CLEANED_DIR: str = str(BASE_DIR / "storage" / "cleaned")
    EVALUATION_DIR: str = str(BASE_DIR / "storage" / "evaluation")
    TEXT_UPLOAD_DIR: str = str(BASE_DIR / "storage" / "text_datasets")
    IMAGE_UPLOAD_DIR: str = str(BASE_DIR / "storage" / "image_datasets")
    IMAGE_THUMBNAIL_DIR: str = str(BASE_DIR / "storage" / "image_thumbnails")
    AUDIO_UPLOAD_DIR: str = str(BASE_DIR / "storage" / "audio_datasets")
    CONVERSATION_UPLOAD_DIR: str = str(BASE_DIR / "storage" / "conversation_datasets")
    PENDING_UPLOAD_DIR: str = str(BASE_DIR / "storage" / "pending_uploads")
    PREVIEW_MAX_ROWS: int = 20

    # Isolation Forest consistent preprocessing & contamination settings
    ANOMALY_CONTAMINATION: str = "auto"
    ANOMALY_N_ESTIMATORS: int = 100
    ANOMALY_RANDOM_STATE: int = 42
    ANOMALY_MIN_ROBUST_Z: float = 2.5

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        path = Path(self.UPLOAD_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def cleaned_path(self) -> Path:
        path = Path(self.CLEANED_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def evaluation_path(self) -> Path:
        path = Path(self.EVALUATION_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def text_upload_path(self) -> Path:
        path = Path(self.TEXT_UPLOAD_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def image_upload_path(self) -> Path:
        path = Path(self.IMAGE_UPLOAD_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def image_thumbnail_path(self) -> Path:
        path = Path(self.IMAGE_THUMBNAIL_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def audio_upload_path(self) -> Path:
        path = Path(self.AUDIO_UPLOAD_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def conversation_upload_path(self) -> Path:
        path = Path(self.CONVERSATION_UPLOAD_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def pending_upload_path(self) -> Path:
        path = Path(self.PENDING_UPLOAD_DIR)
        if not path.is_absolute():
            path = (BASE_DIR / path).resolve()
        return path

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @field_validator("MAX_UPLOAD_SIZE_MB")
    @classmethod
    def validate_upload_size(cls, value: int) -> int:
        if value < 1 or value > 200:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be between 1 and 200.")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
