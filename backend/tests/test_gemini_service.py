"""Unit tests for GeminiService (mocked google-genai client, zero live calls)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from app.core.errors import (
    GeminiAuthError,
    GeminiConfigError,
    GeminiModelError,
    GeminiQuotaError,
    GeminiRateLimitError,
    GeminiServiceError,
    GeminiTimeoutError,
)
from app.core.logging import SecretRedactionFilter
from app.services.gemini_service import GeminiService


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str = "", response_json: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.response_json = response_json


class _FakeClient:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, *, model: str, contents: str, config) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _service(
    outcomes: list[object],
    *,
    api_key: str = "AIzaTestFakeKeyValue1234567890",
    model_name: str = "gemini-2.5-flash",
    max_retries: int = 2,
    sleeps: list[float] | None = None,
) -> tuple[GeminiService, _FakeClient, list[tuple[str, float]]]:
    fake = _FakeClient(outcomes)
    created: list[tuple[str, float]] = []

    def factory(key: str, timeout: float) -> _FakeClient:
        created.append((key, timeout))
        return fake

    service = GeminiService(
        api_key=api_key,
        model_name=model_name,
        timeout_seconds=15.0,
        max_retries=max_retries,
        base_backoff_seconds=0.5,
        client_factory=factory,
        sleep_fn=(sleeps.append if sleeps is not None else lambda _d: None),
    )
    return service, fake, created


def test_missing_and_placeholder_api_key_rejected() -> None:
    for bad_key in ("", "   ", "your_gemini_api_key_here"):
        svc, _fake, created = _service([], api_key=bad_key)
        with pytest.raises(GeminiConfigError):
            svc.generate_response(system_instruction="sys", question="q", context="ctx")
        assert created == []
        assert svc.is_initialized is False


def test_successful_response_reuses_client_and_preserves_model() -> None:
    svc, fake, created = _service(
        [
            SimpleNamespace(text="First answer [S1]."),
            SimpleNamespace(text="Second answer [S2]."),
        ],
        model_name="gemini-2.5-flash",
    )
    assert svc.is_initialized is False

    a1 = svc.generate_response(system_instruction="Be grounded.", question="Q1?", context="CTX1")
    a2 = svc.generate_response(system_instruction="Be grounded.", question="Q2?", context="CTX2")

    assert a1 == "First answer [S1]."
    assert a2 == "Second answer [S2]."
    assert svc.is_initialized is True
    assert len(created) == 1  # client created once and reused
    assert created[0][1] == 15.0
    assert [c["model"] for c in fake.calls] == ["gemini-2.5-flash", "gemini-2.5-flash"]
    assert fake.calls[0]["config"].system_instruction == "Be grounded."
    assert "CTX1" in fake.calls[0]["contents"]
    assert "Q1?" in fake.calls[0]["contents"]


def test_empty_response_raises_service_error() -> None:
    for empty_text in (None, "", "   "):
        svc, _fake, _created = _service([SimpleNamespace(text=empty_text)])
        with pytest.raises(GeminiServiceError):
            svc.generate_response(system_instruction="sys", question="q", context="ctx")


def test_auth_error_not_retried_and_redacts_key() -> None:
    secret_key = "AIzaSecretFakeApiKey987654321000"
    svc, fake, _created = _service(
        [_FakeAPIError(400, f"API key not valid: {secret_key}")],
        api_key=secret_key,
    )
    with pytest.raises(GeminiAuthError) as exc_info:
        svc.generate_response(system_instruction="sys", question="q", context="ctx")
    assert len(fake.calls) == 1  # permanent error, no retry
    assert secret_key not in exc_info.value.detail


def test_unavailable_model_not_retried_and_never_switches() -> None:
    svc, fake, _created = _service(
        [_FakeAPIError(404, "Model gemini-custom not found")],
        model_name="gemini-custom",
    )
    with pytest.raises(GeminiModelError):
        svc.generate_response(system_instruction="sys", question="q", context="ctx")
    assert [c["model"] for c in fake.calls] == ["gemini-custom"]


def test_quota_exhaustion_not_retried() -> None:
    sleeps: list[float] = []
    svc, fake, _created = _service(
        [_FakeAPIError(429, "Quota exceeded for quota metric per day")],
        sleeps=sleeps,
    )
    with pytest.raises(GeminiQuotaError):
        svc.generate_response(system_instruction="sys", question="q", context="ctx")
    assert len(fake.calls) == 1
    assert sleeps == []


def test_rate_limit_retries_with_backoff_then_succeeds() -> None:
    sleeps: list[float] = []
    svc, fake, _created = _service(
        [
            _FakeAPIError(429, "Too many requests"),
            SimpleNamespace(text="Recovered [S1]."),
        ],
        max_retries=2,
        sleeps=sleeps,
    )
    result = svc.generate_response(system_instruction="sys", question="q", context="ctx")
    assert result == "Recovered [S1]."
    assert len(fake.calls) == 2
    assert sleeps == [0.5]


def test_rate_limit_exhausts_retries_and_raises() -> None:
    sleeps: list[float] = []
    svc, fake, _created = _service(
        [
            _FakeAPIError(429, "Too many requests"),
            _FakeAPIError(429, "Too many requests"),
            _FakeAPIError(429, "Too many requests"),
        ],
        max_retries=2,
        sleeps=sleeps,
    )
    with pytest.raises(GeminiRateLimitError):
        svc.generate_response(system_instruction="sys", question="q", context="ctx")
    assert len(fake.calls) == 3
    assert sleeps == [0.5, 1.0]


def test_timeout_retries_then_raises() -> None:
    sleeps: list[float] = []
    svc, fake, _created = _service(
        [TimeoutError("deadline"), TimeoutError("deadline")],
        max_retries=1,
        sleeps=sleeps,
    )
    with pytest.raises(GeminiTimeoutError):
        svc.generate_response(system_instruction="sys", question="q", context="ctx")
    assert len(fake.calls) == 2
    assert sleeps == [0.5]


def test_service_unavailable_retries_then_raises() -> None:
    sleeps: list[float] = []
    svc, fake, _created = _service(
        [_FakeAPIError(503, "Service unavailable"), _FakeAPIError(503, "Service unavailable")],
        max_retries=1,
        sleeps=sleeps,
    )
    with pytest.raises(GeminiServiceError):
        svc.generate_response(system_instruction="sys", question="q", context="ctx")
    assert len(fake.calls) == 2
    assert sleeps == [0.5]


def test_secret_redaction_filter_masks_gemini_keys() -> None:
    log_filter = SecretRedactionFilter()
    key = "AIzaTestFakeKeyValue1234567890"
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg="Upstream failed key=%s header x-goog-api-key: %s",
        args=(key, key),
        exc_info=None,
    )
    assert log_filter.filter(record) is True
    rendered = record.getMessage()
    assert key not in rendered
    assert "[REDACTED]" in rendered
