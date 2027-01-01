"""Gemini embedding service using the official google-genai SDK."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import GeminiConfigError, RepoPilotError
from app.core.logging import get_logger
from app.services.gemini_service import _classify_gemini_exception, _default_client_factory

logger = get_logger(__name__)

DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_EMBEDDING_DIM = 768
DEFAULT_EMBEDDING_BATCH_SIZE = 4
DEFAULT_EMBEDDING_BATCH_DELAY_SECONDS = 5.0
DEFAULT_EMBEDDING_MAX_RPM = 60
DEFAULT_EMBEDDING_MAX_TPM = 20000
DEFAULT_MAX_BATCH_TOKENS = 4000
RATE_WINDOW_SECONDS = 60.0
EMBEDDING_DIMENSION = DEFAULT_GEMINI_EMBEDDING_DIM
MAX_RETRY_DELAY_SECONDS = 120.0

TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY = "RETRIEVAL_QUERY"

_RETRY_IN_TEXT_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_RETRY_DELAY_SECONDS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$", re.IGNORECASE)


def _parse_delay_value(raw: Any) -> float | None:
    """Parse a numeric or '<n>s' retry delay into bounded non-negative seconds."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return min(val, MAX_RETRY_DELAY_SECONDS)
        return None
    if isinstance(raw, str):
        match = _RETRY_DELAY_SECONDS_RE.match(raw)
        if match:
            val = float(match.group(1))
            if math.isfinite(val) and val >= 0.0:
                return min(val, MAX_RETRY_DELAY_SECONDS)
    return None


def _extract_retry_delay_from_payload(payload: Any) -> float | None:
    """Find Google RPC RetryInfo.retryDelay inside nested dicts/lists."""
    if isinstance(payload, dict):
        if "retryDelay" in payload:
            parsed = _parse_delay_value(payload["retryDelay"])
            if parsed is not None:
                return parsed
        for value in payload.values():
            found = _extract_retry_delay_from_payload(value)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _extract_retry_delay_from_payload(item)
            if found is not None:
                return found
    return None


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Extract Retry-After header or SDK retryDelay hint when available."""
    for headers in (
        getattr(exc, "headers", None),
        getattr(getattr(exc, "response", None), "headers", None),
    ):
        if headers is not None and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() == "retry-after":
                    parsed = _parse_delay_value(value)
                    if parsed is not None:
                        return parsed

    for attr in ("retry_delay", "details", "response_json"):
        value = getattr(exc, attr, None)
        if value is not None:
            parsed = _parse_delay_value(value) if attr == "retry_delay" else _extract_retry_delay_from_payload(value)
            if parsed is not None:
                return parsed

    match = _RETRY_IN_TEXT_RE.search(str(exc))
    if match:
        return _parse_delay_value(match.group(1))
    return None


def estimate_tokens(text: str) -> int:
    """Conservatively estimate input tokens for code/text without extra API calls."""
    if not text:
        return 1
    return max(1, math.ceil(len(text) / 3))


def _l2_normalize(vector: list[float]) -> list[float]:
    """L2-normalize a vector using stdlib math."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class Embedder:
    """Thread-safe, lazy-loaded Gemini embedding client wrapper."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_GEMINI_EMBEDDING_MODEL,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        batch_delay_seconds: float = DEFAULT_EMBEDDING_BATCH_DELAY_SECONDS,
        max_requests_per_minute: int = DEFAULT_EMBEDDING_MAX_RPM,
        max_tokens_per_minute: int = DEFAULT_EMBEDDING_MAX_TPM,
        max_batch_tokens: int | None = None,
        normalize_embeddings: bool = True,
        expected_dim: int = DEFAULT_GEMINI_EMBEDDING_DIM,
        api_key: str = "",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 1.0,
        client_factory: Callable[[str, float], Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self._model_name = model_name.strip()
        self._batch_size = max(1, batch_size)
        self._batch_delay_seconds = max(0.0, batch_delay_seconds)
        self._max_requests_per_minute = max(1, max_requests_per_minute)
        self._max_tokens_per_minute = max(1, max_tokens_per_minute)
        raw_batch_budget = (
            min(DEFAULT_MAX_BATCH_TOKENS, self._max_tokens_per_minute)
            if max_batch_tokens is None
            else max_batch_tokens
        )
        self._max_batch_tokens = max(1, min(raw_batch_budget, self._max_tokens_per_minute))
        self._normalize_embeddings = normalize_embeddings
        self._expected_dim = expected_dim
        self._api_key = api_key.strip()
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._base_backoff_seconds = max(0.0, base_backoff_seconds)
        self._client_factory = client_factory or _default_client_factory
        self._sleep_fn = sleep_fn or time.sleep
        self._monotonic_fn = monotonic_fn or time.monotonic

        self._client: Any = None
        self._lock = threading.Lock()
        self._throttle_lock = threading.Lock()
        self._next_allowed_time: float | None = None
        # Each entry is (scheduled_monotonic_timestamp, estimated_input_tokens).
        self._usage_window: deque[tuple[float, int]] = deque()

    @property
    def is_loaded(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def batch_delay_seconds(self) -> float:
        return self._batch_delay_seconds

    @property
    def max_requests_per_minute(self) -> int:
        return self._max_requests_per_minute

    @property
    def max_tokens_per_minute(self) -> int:
        return self._max_tokens_per_minute

    @property
    def max_batch_tokens(self) -> int:
        return self._max_batch_tokens

    @property
    def expected_dim(self) -> int:
        return self._expected_dim

    def _ensure_api_key(self) -> None:
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Set it in the root .env file."
            )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is not None:
                return self._client
            self._ensure_api_key()
            logger.info(
                "Initializing Gemini embedding client for model '%s' (%dd)...",
                self._model_name,
                self._expected_dim,
            )
            self._client = self._client_factory(self._api_key, self._timeout_seconds)
            return self._client

    def _validate_and_normalize(self, raw_vector: Any) -> list[float]:
        vector = [
            float(v)
            for v in (raw_vector.tolist() if hasattr(raw_vector, "tolist") else raw_vector)
        ]
        if len(vector) != self._expected_dim:
            raise RepoPilotError(
                f"Unexpected embedding dimension {len(vector)}; expected {self._expected_dim}.",
                error_code="EMBEDDING_DIMENSION_MISMATCH",
            )
        if self._normalize_embeddings:
            return _l2_normalize(vector)
        return vector

    def _acquire_throttle_slot(self, estimated_tokens: int) -> None:
        """Reserve the next allowed request slot under spacing, RPM, and TPM limits."""
        tokens = max(1, estimated_tokens)
        if tokens > self._max_tokens_per_minute:
            logger.warning(
                "Single embedding input (~%d tokens) exceeds configured TPM budget (%d).",
                tokens,
                self._max_tokens_per_minute,
            )

        with self._throttle_lock:
            now = self._monotonic_fn()
            cutoff_now = now - RATE_WINDOW_SECONDS
            while self._usage_window and self._usage_window[0][0] <= cutoff_now:
                self._usage_window.popleft()

            candidate = (
                now
                if self._next_allowed_time is None
                else max(now, self._next_allowed_time)
            )

            while True:
                cutoff = candidate - RATE_WINDOW_SECONDS
                active = [entry for entry in self._usage_window if entry[0] > cutoff]

                if len(active) >= self._max_requests_per_minute:
                    oldest_ts = active[len(active) - self._max_requests_per_minute][0]
                    next_candidate = oldest_ts + RATE_WINDOW_SECONDS
                    if next_candidate > candidate:
                        candidate = next_candidate
                        continue

                used_tokens = sum(entry[1] for entry in active)
                if active and used_tokens + tokens > self._max_tokens_per_minute:
                    if tokens > self._max_tokens_per_minute:
                        # Single oversized input waits for the current window to drain.
                        next_candidate = active[-1][0] + RATE_WINDOW_SECONDS
                    else:
                        excess = used_tokens + tokens - self._max_tokens_per_minute
                        freed = 0
                        next_candidate = candidate
                        for entry_ts, entry_tokens in active:
                            freed += entry_tokens
                            next_candidate = entry_ts + RATE_WINDOW_SECONDS
                            if freed >= excess:
                                break
                    if next_candidate > candidate:
                        candidate = next_candidate
                        continue

                break

            wait_seconds = candidate - now
            self._usage_window.append((candidate, tokens))
            self._next_allowed_time = candidate + self._batch_delay_seconds

        if wait_seconds > 0.0:
            self._sleep_fn(wait_seconds)

    def _defer_next_slot(self, delay_seconds: float) -> None:
        """Push the shared throttle forward to honor backoff or Retry-After."""
        if delay_seconds <= 0.0:
            return
        with self._throttle_lock:
            target = self._monotonic_fn() + delay_seconds
            if self._next_allowed_time is None or target > self._next_allowed_time:
                self._next_allowed_time = target

    def _embed_batch(
        self,
        client: Any,
        batch: list[str],
        *,
        task_type: str,
    ) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._expected_dim,
        )

        batch_tokens = sum(estimate_tokens(item) for item in batch)
        last_error: RepoPilotError | None = None
        for attempt in range(self._max_retries + 1):
            self._acquire_throttle_slot(batch_tokens)
            try:
                response = client.models.embed_content(
                    model=self._model_name,
                    contents=batch,
                    config=config,
                )
            except Exception as exc:
                classified = _classify_gemini_exception(exc)
                last_error = classified.error
                logger.warning(
                    "Gemini embedding call failed (attempt %d/%d) [%s]: %s",
                    attempt + 1,
                    self._max_retries + 1,
                    classified.error.error_code,
                    type(exc).__name__,
                )
                if not classified.retryable or attempt >= self._max_retries:
                    raise classified.error from None
                retry_hint = _extract_retry_delay_seconds(exc)
                delay = (
                    retry_hint
                    if retry_hint is not None
                    else self._base_backoff_seconds * (2**attempt)
                )
                self._defer_next_slot(delay)
                continue

            raw_embeddings = getattr(response, "embeddings", None)
            if not raw_embeddings or len(raw_embeddings) != len(batch):
                raise RepoPilotError(
                    "Embedding count did not match input chunk count.",
                    error_code="EMBEDDING_ERROR",
                )

            vectors: list[list[float]] = []
            for item in raw_embeddings:
                values = getattr(item, "values", None)
                if values is None:
                    raise RepoPilotError(
                        "Gemini returned an empty embedding vector.",
                        error_code="EMBEDDING_ERROR",
                    )
                vectors.append(self._validate_and_normalize(values))
            return vectors

        raise last_error or RepoPilotError(
            "Failed to generate Gemini embeddings.",
            error_code="EMBEDDING_ERROR",
        )

    def _build_batches(self, texts: list[str]) -> list[list[str]]:
        """Group texts up to batch_size while splitting batches over max_batch_tokens."""
        batches: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0

        for text in texts:
            item_tokens = estimate_tokens(text)
            if current and (
                len(current) >= self._batch_size
                or current_tokens + item_tokens > self._max_batch_tokens
            ):
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(text)
            current_tokens += item_tokens

        if current:
            batches.append(current)
        return batches

    def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str = TASK_TYPE_DOCUMENT,
    ) -> list[list[float]]:
        """Embed a list of strings in token-aware batches and validate vector dimensions."""
        if not texts:
            return []

        client = self._get_client()
        all_vectors: list[list[float]] = []

        for batch in self._build_batches(texts):
            all_vectors.extend(self._embed_batch(client, batch, task_type=task_type))

        if len(all_vectors) != len(texts):
            raise RepoPilotError(
                "Embedding count did not match input chunk count.",
                error_code="EMBEDDING_ERROR",
            )
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string using RETRIEVAL_QUERY task type."""
        cleaned = text.strip()
        if not cleaned:
            raise RepoPilotError(
                "Query text cannot be empty.",
                error_code="VALIDATION_ERROR",
            )
        return self.embed_texts([cleaned], task_type=TASK_TYPE_QUERY)[0]


_embedder_instance: Embedder | None = None
_embedder_lock = threading.Lock()


def get_embedder(settings: Settings | None = None) -> Embedder:
    """Return shared lazy Gemini Embedder instance configured by Settings."""
    global _embedder_instance
    if _embedder_instance is not None:
        return _embedder_instance
    with _embedder_lock:
        if _embedder_instance is None:
            cfg = settings or get_settings()
            _embedder_instance = Embedder(
                model_name=cfg.gemini_embedding_model,
                batch_size=cfg.embedding_batch_size,
                batch_delay_seconds=cfg.embedding_batch_delay_seconds,
                max_requests_per_minute=cfg.embedding_max_rpm,
                max_tokens_per_minute=cfg.embedding_max_tpm,
                normalize_embeddings=True,
                expected_dim=cfg.embedding_output_dim,
                api_key=cfg.gemini_api_key,
                timeout_seconds=cfg.gemini_timeout_seconds,
                max_retries=cfg.gemini_max_retries,
            )
    return _embedder_instance


def reset_embedder() -> None:
    """Clear cached Embedder singleton (intended for tests)."""
    global _embedder_instance
    with _embedder_lock:
        _embedder_instance = None
