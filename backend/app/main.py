"""FastAPI application entry point for RepoPilot."""

import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ask import router as ask_router
from app.api.health import router as health_router
from app.api.messages import router as messages_router
from app.api.overview import router as overview_router
from app.api.repos import router as repos_router
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.db.sqlite import init_db, recover_interrupted_jobs
from app.services.vector_store import VectorStore

logger = get_logger(__name__)


def _cleanup_temp_dir(temp_dir: str) -> None:
    """Remove leftover temporary extraction directories on startup."""
    path = Path(temp_dir)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        return
    for entry in path.iterdir():
        try:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove leftover temp entry: %s", entry.name)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run startup DB init, stuck-job recovery, and temp dir cleanup."""
    configure_logging()
    settings = get_settings()
    init_db(settings.sqlite_db_path)
    recovered = recover_interrupted_jobs(settings.sqlite_db_path)
    if recovered:
        vector_store = VectorStore(
            settings.chroma_persist_dir,
            embedding_model=settings.active_embedding_model,
            embedding_dim=settings.active_embedding_dim,
        )
        legacy_store = VectorStore(settings.chroma_persist_dir)
        for repo_id in recovered:
            vector_store.delete_collection(repo_id)
            legacy_store.delete_collection(repo_id)
        vector_store.close()
        legacy_store.close()
        logger.info("Marked %d stuck job(s) failed and cleaned ChromaDB collections.", len(recovered))
    _cleanup_temp_dir(settings.temp_dir)
    if not settings.has_gemini_key:
        logger.warning("GEMINI_API_KEY is not set. Needed starting Day 3.")
    logger.info("RepoPilot backend started.")
    yield
    logger.info("RepoPilot backend shutting down.")


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="RepoPilot API",
        version="0.1.0",
        description="Read-only GitHub repository intelligence backend.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(repos_router)
    app.include_router(ask_router)
    app.include_router(messages_router)
    app.include_router(overview_router)
    return app


app = create_app()
