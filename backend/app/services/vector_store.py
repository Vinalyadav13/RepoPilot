"""Persistent ChromaDB vector store with explicit cosine-distance handling."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.errors import RepoPilotError
from app.core.logging import get_logger
from app.services.chunker import CodeChunk

logger = get_logger(__name__)

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True)
class SearchResult:
    """A retrieved code chunk with raw cosine distance and converted similarity."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


def distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (0=identical, 2=opposite) to similarity.

    ChromaDB returns cosine *distance* = 1 - cosine_similarity.
    Lower distance means greater similarity.
    """
    return round(1.0 - float(distance), 4)


def collection_name_for_repo(
    repo_id: str,
    *,
    embedding_model: str | None = None,
    embedding_dim: int | None = None,
) -> str:
    """Build a valid ChromaDB collection name (3-63 chars) for a repository ID.

    When embedding_model and/or embedding_dim are provided, includes a
    deterministic namespace hash so vectors from different models or dimensions
    never mix inside the same collection.
    """
    sanitized = _SAFE_ID_RE.sub("_", repo_id).strip("_-")
    if not sanitized:
        raise ValueError("Repository ID must contain alphanumeric characters.")

    if embedding_model or embedding_dim is not None:
        model_part = (embedding_model or "default").strip().lower()
        dim_part = str(embedding_dim) if embedding_dim is not None else "any"
        ns_hash = hashlib.sha1(f"{model_part}:{dim_part}".encode("utf-8")).hexdigest()[:8]
        dim_slug = f"{dim_part}d" if embedding_dim is not None else "any"
        prefix = f"rp_{ns_hash}_{dim_slug}_"
        max_repo_len = max(1, 63 - len(prefix))
        return f"{prefix}{sanitized[:max_repo_len]}"

    name = f"repopilot_{sanitized}"
    return name[:63]


class VectorStore:
    """Manages per-repository persistent ChromaDB collections using cosine distance."""

    def __init__(
        self,
        persist_dir: str,
        *,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        self._persist_dir = Path(persist_dir)
        self._embedding_model = embedding_model
        self._embedding_dim = embedding_dim
        self._client: Any = None

    @property
    def persist_dir(self) -> Path:
        return self._persist_dir

    def _collection_name(self, repo_id: str) -> str:
        return collection_name_for_repo(
            repo_id,
            embedding_model=self._embedding_model,
            embedding_dim=self._embedding_dim,
        )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self._persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        return self._client

    def _get_existing_collection(self, repo_id: str) -> Any | None:
        client = self._get_client()
        name = self._collection_name(repo_id)
        try:
            return client.get_collection(name=name)
        except Exception:
            return None

    def get_or_create_collection(self, repo_id: str) -> Any:
        """Create or reopen a repo collection explicitly configured for cosine distance."""
        client = self._get_client()
        name = self._collection_name(repo_id)
        return client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def collection_exists(self, repo_id: str) -> bool:
        return self._get_existing_collection(repo_id) is not None

    def upsert_chunks(
        self,
        repo_id: str,
        chunks: list[CodeChunk],
        embeddings: list[list[float]],
        *,
        batch_size: int = 64,
    ) -> int:
        """Insert or update chunks and precomputed embeddings into the repo collection."""
        if len(chunks) != len(embeddings):
            raise RepoPilotError(
                "Chunk count does not match embedding count.",
                error_code="VECTOR_STORE_ERROR",
            )
        if not chunks:
            return 0

        try:
            collection = self.get_or_create_collection(repo_id)
            step = max(1, batch_size)
            for start in range(0, len(chunks), step):
                c_batch = chunks[start : start + step]
                e_batch = embeddings[start : start + step]
                collection.upsert(
                    ids=[c.chunk_id for c in c_batch],
                    embeddings=e_batch,
                    documents=[c.content for c in c_batch],
                    metadatas=[
                        {
                            "repo_id": c.repo_id,
                            "file_path": c.file_path,
                            "start_line": c.start_line,
                            "end_line": c.end_line,
                            "language": c.language,
                            "symbol_name": c.symbol_name or "",
                            "symbol_type": c.symbol_type,
                            "chunk_index": c.chunk_index,
                        }
                        for c in c_batch
                    ],
                )
            return len(chunks)
        except RepoPilotError:
            raise
        except Exception as exc:
            logger.exception("ChromaDB upsert failed for %s: %s", repo_id, type(exc).__name__)
            raise RepoPilotError(
                "Failed to store code vectors in ChromaDB.",
                error_code="VECTOR_STORE_ERROR",
            ) from exc

    def query(
        self,
        repo_id: str,
        query_embedding: list[float],
        *,
        top_k: int = 8,
        max_distance: float = 0.75,
    ) -> list[SearchResult]:
        """Retrieve chunks ordered by ascending cosine distance (most similar first)."""
        collection = self._get_existing_collection(repo_id)
        if collection is None:
            return []

        total = collection.count()
        if total == 0:
            return []

        try:
            raw = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(max(1, top_k), total),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.exception("ChromaDB query failed for %s: %s", repo_id, type(exc).__name__)
            raise RepoPilotError(
                "Failed to query code vectors from ChromaDB.",
                error_code="VECTOR_STORE_ERROR",
            ) from exc

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for chunk_id, content, meta, distance in zip(ids, documents, metadatas, distances):
            dist = float(distance)
            if dist > max_distance:
                continue
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    content=content,
                    metadata=dict(meta or {}),
                    distance=dist,
                    similarity=distance_to_similarity(dist),
                )
            )

        results.sort(key=lambda r: r.distance)
        return results

    def count(self, repo_id: str) -> int:
        collection = self._get_existing_collection(repo_id)
        if collection is None:
            return 0
        return int(collection.count())

    def get_existing_ids(self, repo_id: str) -> set[str]:
        """Return chunk IDs already persisted for a repository collection."""
        collection = self._get_existing_collection(repo_id)
        if collection is None:
            return set()
        try:
            raw = collection.get(include=[])
            return set(raw.get("ids") or [])
        except Exception as exc:
            logger.exception(
                "ChromaDB get_existing_ids failed for %s: %s",
                repo_id,
                type(exc).__name__,
            )
            raise RepoPilotError(
                "Failed to read existing chunk IDs from ChromaDB.",
                error_code="VECTOR_STORE_ERROR",
            ) from exc

    def delete_collection(self, repo_id: str) -> bool:
        """Delete a repository's ChromaDB collection if it exists.

        Returns False only when the collection genuinely does not exist.
        Raises RepoPilotError on actual deletion failures.
        """
        from chromadb.errors import NotFoundError

        client = self._get_client()
        name = self._collection_name(repo_id)
        try:
            client.delete_collection(name=name)
            logger.info("Deleted ChromaDB collection '%s'.", name)
            return True
        except NotFoundError:
            return False
        except Exception as exc:
            logger.exception("Failed to delete collection '%s': %s", name, type(exc).__name__)
            raise RepoPilotError(
                "Failed to delete repository vector collection.",
                error_code="VECTOR_STORE_ERROR",
            ) from exc

    def close(self) -> None:
        """Release cached ChromaDB client reference safely.

        ChromaDB 1.x shares PersistentClient system instances per path inside
        SharedSystemClient; stopping `_system` directly would leave a dead
        cached instance for subsequent clients in the same process.
        """
        self._client = None
