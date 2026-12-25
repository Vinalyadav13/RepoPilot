"""Gemini API client service using the official google-genai SDK."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import (
    GeminiAuthError,
    GeminiConfigError,
    GeminiModelError,
    GeminiQuotaError,
    GeminiRateLimitError,
    GeminiServiceError,
    GeminiTimeoutError,
    RepoPilotError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


class _ClassifiedGeminiError:
    def __init__(self, error: RepoPilotError, *, retryable: bool) -> None:
        self.error = error
        self.retryable = retryable


def _extract_error_text(exc: Exception) -> str:
    """Extract lowercase diagnostic text safely without exposing it to clients."""
    parts = [str(exc)]
    response_json = getattr(exc, "response_json", None)
    if response_json:
        parts.append(str(response_json))
    return " ".join(parts).lower()


def _is_quota_exhaustion(text: str) -> bool:
    quota_markers = (
        "quota exceeded",
        "exceeded your current quota",
        "billing",
        "limit: 0",
        "per day",
        "daily limit",
        "insufficient quota",
    )
    return any(marker in text for marker in quota_markers)


def _classify_gemini_exception(exc: Exception) -> _ClassifiedGeminiError:
    """Map SDK/network errors to domain errors and mark transient vs permanent."""
    if isinstance(exc, RepoPilotError):
        return _ClassifiedGeminiError(exc, retryable=False)

    if isinstance(exc, TimeoutError):
        return _ClassifiedGeminiError(
            GeminiTimeoutError("Gemini request timed out. Please try again."),
            retryable=True,
        )

    code = getattr(exc, "code", None)
    exc_name = type(exc).__name__.lower()
    text = _extract_error_text(exc)

    if "timeout" in exc_name or "timed out" in text or "deadline exceeded" in text:
        return _ClassifiedGeminiError(
            GeminiTimeoutError("Gemini request timed out. Please try again."),
            retryable=True,
        )

    if code in (401, 403) or "api key not valid" in text or "api_key_invalid" in text:
        return _ClassifiedGeminiError(
            GeminiAuthError("Gemini authentication failed. Check GEMINI_API_KEY configuration."),
            retryable=False,
        )

    if code == 404 or ("model" in text and "not found" in text):
        return _ClassifiedGeminiError(
            GeminiModelError("Configured Gemini model is unavailable or not found."),
            retryable=False,
        )

    if code == 429 or "resource_exhausted" in text:
        if _is_quota_exhaustion(text):
            return _ClassifiedGeminiError(
                GeminiQuotaError("Gemini API quota exhausted. Check billing or try later."),
                retryable=False,
            )
        return _ClassifiedGeminiError(
            GeminiRateLimitError("Gemini API rate limit reached. Please retry shortly."),
            retryable=True,
        )

    if code == 408 or code == 504:
        return _ClassifiedGeminiError(
            GeminiTimeoutError("Gemini request timed out. Please try again."),
            retryable=True,
        )

    if code in (500, 502, 503):
        return _ClassifiedGeminiError(
            GeminiServiceError("Gemini service is temporarily unavailable."),
            retryable=True,
        )

    if isinstance(code, int) and 400 <= code < 500:
        return _ClassifiedGeminiError(
            GeminiServiceError("Gemini rejected the request."),
            retryable=False,
        )

    return _ClassifiedGeminiError(
        GeminiServiceError("Failed to generate answer from Gemini."),
        retryable=False,
    )


def _default_client_factory(api_key: str, timeout_seconds: float) -> Any:
    """Create a configured google-genai Client with HTTP timeout in milliseconds."""
    from google import genai
    from google.genai import types

    timeout_ms = max(1000, int(timeout_seconds * 1000))
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


class GeminiService:
    """Reusable Gemini API wrapper with bounded retries and safe error handling."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 1.0,
        client_factory: Callable[[str, float], Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model_name = model_name.strip()
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._base_backoff_seconds = max(0.0, base_backoff_seconds)
        self._client_factory = client_factory or _default_client_factory
        self._sleep_fn = sleep_fn or time.sleep
        self._client: Any = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_initialized(self) -> bool:
        return self._client is not None

    def _ensure_api_key(self) -> None:
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Set it in the root .env file."
            )

    def _get_client(self) -> Any:
        self._ensure_api_key()
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                self._client = self._client_factory(self._api_key, self._timeout_seconds)
                logger.info("Initialized Gemini client for model '%s'.", self._model_name)
        return self._client

    def generate_response(
        self,
        *,
        system_instruction: str,
        question: str,
        context: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1500,
    ) -> str:
        """Send grounded prompt to Gemini using the exact configured model."""
        if not self._model_name:
            raise GeminiConfigError("GEMINI_MODEL is not configured.")

        client = self._get_client()
        from google.genai import types

        prompt = f"{context}\n\nUser Question:\n{question}"
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        last_error: RepoPilotError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
            except Exception as exc:
                classified = _classify_gemini_exception(exc)
                last_error = classified.error
                logger.warning(
                    "Gemini call failed (attempt %d/%d) [%s]: %s",
                    attempt + 1,
                    self._max_retries + 1,
                    classified.error.error_code,
                    type(exc).__name__,
                )
                if not classified.retryable or attempt >= self._max_retries:
                    raise classified.error from None
                delay = self._base_backoff_seconds * (2**attempt)
                self._sleep_fn(delay)
                continue

            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise GeminiServiceError("Gemini returned an empty response.")
            return text.strip()

        raise last_error or GeminiServiceError("Failed to generate answer from Gemini.")


_gemini_service: GeminiService | None = None
_gemini_lock = threading.Lock()


def get_gemini_service(settings: Settings | None = None) -> GeminiService:
    """Return shared lazy GeminiService instance reusing one API client."""
    global _gemini_service
    if _gemini_service is not None:
        return _gemini_service
    with _gemini_lock:
        if _gemini_service is None:
            cfg = settings or get_settings()
            _gemini_service = GeminiService(
                api_key=cfg.gemini_api_key,
                model_name=cfg.gemini_model,
                timeout_seconds=cfg.gemini_timeout_seconds,
                max_retries=cfg.gemini_max_retries,
            )
    return _gemini_service


def reset_gemini_service() -> None:
    """Clear cached GeminiService singleton (intended for tests)."""
    global _gemini_service
    with _gemini_lock:
        _gemini_service = None
