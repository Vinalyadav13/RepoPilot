"""Health check API route."""

from fastapi import APIRouter

from app.core.config import get_settings
from app.core.errors import RepoPilotError
from app.db.sqlite import check_db

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Confirm API process and SQLite database are reachable."""
    settings = get_settings()
    try:
        check_db(settings.sqlite_db_path)
    except Exception as exc:
        raise RepoPilotError(
            "Database connectivity check failed.",
            error_code="DATABASE_UNAVAILABLE",
        ) from exc

    return {
        "status": "ok",
        "database": "ok",
        "gemini_configured": "yes" if settings.has_gemini_key else "no",
    }
