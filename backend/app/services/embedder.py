"""Lazy-loaded CPU embedding service using Sentence Transformers."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import RepoPilotError
from app.core.logging import get_logger

logger = get_logger(__name__)

EMBEDDING_DIMENSION = 384


def _default_model_loader(model_name: str) -> Any:
    """Import SentenceTransformer lazily so FastAPI startup stays light."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


class Embedder:
    """Thread-safe, lazy-loaded wrapper around SentenceTransformer."""

    def __init__(
        self,
        *,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 16,
        normalize_embeddings: bool = True,
        expected_dim: int = EMBEDDING_DIMENSION,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._model_name = model_name
        self._batch_size = max(1, batch_size)
        self._normalize_embeddings = normalize_embeddings
        self._expected_dim = expected_dim
        self._model_loader = model_loader or _default_model_loader
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def expected_dim(self) -> int:
        return self._expected_dim

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            logger.info("Loading embedding model '%s' on CPU...", self._model_name)
            try:
                self._model = self._model_loader(self._model_name)
            except Exception as exc:
                logger.exception("Failed to load embedding model: %s", type(exc).__name__)
                raise RepoPilotError(
                    "Failed to load local embedding model.",
                    error_code="EMBEDDING_MODEL_ERROR",
                ) from exc
            logger.info("Embedding model '%s' loaded.", self._model_name)
            return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings in small batches and validate vector dimensions."""
        if not texts:
            return []

        model = self._load_model()
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                raw_vectors = model.encode(
                    batch,
                    batch_size=self._batch_size,
                    normalize_embeddings=self._normalize_embeddings,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            except Exception as exc:
                logger.exception("Embedding batch failed: %s", type(exc).__name__)
                raise RepoPilotError(
                    "Failed to generate embeddings for repository code.",
                    error_code="EMBEDDING_ERROR",
                ) from exc

            for vec in raw_vectors:
                vector = vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]
                if len(vector) != self._expected_dim:
                    raise RepoPilotError(
                        f"Unexpected embedding dimension {len(vector)}; expected {self._expected_dim}.",
                        error_code="EMBEDDING_DIMENSION_MISMATCH",
                    )
                all_vectors.append([float(v) for v in vector])

        if len(all_vectors) != len(texts):
            raise RepoPilotError(
                "Embedding count did not match input chunk count.",
                error_code="EMBEDDING_ERROR",
            )
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        cleaned = text.strip()
        if not cleaned:
            raise RepoPilotError(
                "Query text cannot be empty.",
                error_code="VALIDATION_ERROR",
            )
        return self.embed_texts([cleaned])[0]


_embedder_instance: Embedder | None = None
_embedder_lock = threading.Lock()


def get_embedder(settings: Settings | None = None) -> Embedder:
    """Return shared lazy Embedder instance without triggering model download."""
    global _embedder_instance
    if _embedder_instance is not None:
        return _embedder_instance
    with _embedder_lock:
        if _embedder_instance is None:
            cfg = settings or get_settings()
            _embedder_instance = Embedder(
                model_name=cfg.embedding_model,
                batch_size=cfg.embedding_batch_size,
                normalize_embeddings=True,
                expected_dim=EMBEDDING_DIMENSION,
            )
    return _embedder_instance
