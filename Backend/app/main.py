from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analysis, datasets, upload, users
from app.core.config import get_settings
from app.database.connection import init_db
from app.evaluation.routes import router as evaluation_router
from app.services.file_service import (
    ensure_cleaned_directory,
    ensure_evaluation_directory,
    ensure_upload_directory,
)

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize storage directories and database tables on startup."""
    ensure_upload_directory()
    ensure_cleaned_directory()
    ensure_evaluation_directory()
    init_db()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="2.0.0",
    description="DataGuard AI Phase 2 API — Multi-Agent Data Quality Analysis, Scoring, and Human-Approved Corrections.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-User-Name"],
)


@app.get(f"{settings.API_PREFIX}/health", tags=["System"])
def health_check():
    """Public system health endpoint."""
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "phase": 2,
    }


app.include_router(users.router, prefix=settings.API_PREFIX)
app.include_router(upload.router, prefix=settings.API_PREFIX)
app.include_router(datasets.router, prefix=settings.API_PREFIX)
app.include_router(analysis.router, prefix=settings.API_PREFIX)
app.include_router(evaluation_router, prefix=settings.API_PREFIX)
