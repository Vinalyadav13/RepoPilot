"""Unit tests for Gemini-only embedding service (mocked google-genai client)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.errors import (
    GeminiConfigError,
    GeminiRateLimitError,
    GeminiServiceError,
    RepoPilotError,
)
from app.services.embedder import (
    DEFAULT_GEMINI_EMBEDDING_DIM,
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    Embedder,
    get_embedder,
    reset_embedder,
)


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str = "") -> None:
        super().__init__(message)
        self.code = code


class _FakeGeminiClient:
    def __init__(
        self,
        *,
        dim: int = DEFAULT_GEMINI_EMBEDDING_DIM,
        outcomes: list[object] | None = None,
        fill_value: float = 2.0,
    ) -> None:
        self.dim = dim
        self.fill_value = fill_value
        self._outcomes = list(outcomes) if outcomes is not None else []
        self.calls: list[dict] = []
        self.models = self

    def embed_content(self, *, model: str, contents: list[str], config) -> object:
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self._outcomes:
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[self.fill_value] * self.dim) for _ in contents
            ]
        )


def test_default_embedding_dimension_is_768() -> None:
    assert EMBEDDING_DIMENSION == 768
    assert DEFAULT_GEMINI_EMBEDDING_MODEL == "gemini-embedding-001"


def test_gemini_lazy_load_reuse_batching_task_types_and_normalization() -> None:
    fake_client = _FakeGeminiClient(dim=768, fill_value=2.0)
    created: list[tuple[str, float]] = []

    def factory(key: str, timeout: float) -> _FakeGeminiClient:
        created.append((key, timeout))
        return fake_client

    embedder = Embedder(
        model_name=DEFAULT_GEMINI_EMBEDDING_MODEL,
        batch_size=16,
        normalize_embeddings=True,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=factory,
    )
    assert embedder.is_loaded is False

    # Empty input must not initialize client.
    assert embedder.embed_texts([]) == []
    assert embedder.is_loaded is False
    assert created == []

    # 40 documents batched as [16, 16, 8] with RETRIEVAL_DOCUMENT.
    texts = [f"chunk {i}" for i in range(40)]
    doc_vecs = embedder.embed_texts(texts)
    assert embedder.is_loaded is True
    assert len(created) == 1
    assert len(doc_vecs) == 40
    assert all(len(v) == 768 for v in doc_vecs)
    norm = math.sqrt(sum(x * x for x in doc_vecs[0]))
    assert norm == pytest.approx(1.0, abs=1e-6)
    assert [len(c["contents"]) for c in fake_client.calls] == [16, 16, 8]
    assert all(c["model"] == "gemini-embedding-001" for c in fake_client.calls)
    assert all(c["config"].task_type == TASK_TYPE_DOCUMENT for c in fake_client.calls)
    assert all(c["config"].output_dimensionality == 768 for c in fake_client.calls)

    # Query embedding reuses same client and uses RETRIEVAL_QUERY with 768 dim.
    query_vec = embedder.embed_query("how does validation work?")
    assert len(created) == 1
    assert len(query_vec) == 768
    q_call = fake_client.calls[-1]
    assert q_call["config"].task_type == TASK_TYPE_QUERY
    assert q_call["config"].output_dimensionality == 768


def test_missing_or_placeholder_api_key_raises_config_error() -> None:
    for bad_key in ("", "   ", "your_gemini_api_key_here"):
        embedder = Embedder(
            api_key=bad_key,
            client_factory=lambda _k, _t: _FakeGeminiClient(),
        )
        with pytest.raises(GeminiConfigError):
            embedder.embed_texts(["hello"])
        assert embedder.is_loaded is False


def test_dimension_mismatch_rejected() -> None:
    fake_client = _FakeGeminiClient(dim=384)
    embedder = Embedder(
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: fake_client,
    )
    with pytest.raises(RepoPilotError) as exc_info:
        embedder.embed_texts(["hello"])
    assert exc_info.value.error_code == "EMBEDDING_DIMENSION_MISMATCH"


def test_empty_query_rejected() -> None:
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeGeminiClient(),
    )
    with pytest.raises(RepoPilotError) as exc_info:
        embedder.embed_query("   ")
    assert exc_info.value.error_code == "VALIDATION_ERROR"


def test_empty_embedding_values_and_count_mismatch_rejected() -> None:
    empty_values_client = _FakeGeminiClient(
        outcomes=[SimpleNamespace(embeddings=[SimpleNamespace(values=None)])]
    )
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: empty_values_client,
    )
    with pytest.raises(RepoPilotError) as exc_info:
        embedder.embed_texts(["chunk"])
    assert exc_info.value.error_code == "EMBEDDING_ERROR"

    short_count_client = _FakeGeminiClient(outcomes=[SimpleNamespace(embeddings=[])])
    embedder2 = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: short_count_client,
    )
    with pytest.raises(RepoPilotError) as exc_info2:
        embedder2.embed_texts(["chunk"])
    assert exc_info2.value.error_code == "EMBEDDING_ERROR"


def test_retries_transient_rate_limit_and_stops_on_exhaustion() -> None:
    sleeps: list[float] = []
    ok_response = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)])
    fake_client = _FakeGeminiClient(
        outcomes=[_FakeAPIError(429, "Too many requests"), ok_response]
    )
    embedder = Embedder(
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=2,
        base_backoff_seconds=0.5,
        client_factory=lambda _k, _t: fake_client,
        sleep_fn=sleeps.append,
    )
    vecs = embedder.embed_texts(["chunk"])
    assert len(vecs) == 1
    assert len(fake_client.calls) == 2
    assert sleeps == [0.5]

    exhaust_client = _FakeGeminiClient(
        outcomes=[_FakeAPIError(429, "Too many requests")] * 2
    )
    exhaust_embedder = Embedder(
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=1,
        base_backoff_seconds=0.1,
        client_factory=lambda _k, _t: exhaust_client,
        sleep_fn=lambda _d: None,
    )
    with pytest.raises(GeminiRateLimitError):
        exhaust_embedder.embed_texts(["chunk"])


def test_non_retryable_error_fails_immediately() -> None:
    fake_client = _FakeGeminiClient(outcomes=[RuntimeError("unexpected failure")])
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=2,
        client_factory=lambda _k, _t: fake_client,
        sleep_fn=lambda _d: None,
    )
    with pytest.raises(GeminiServiceError):
        embedder.embed_texts(["chunk"])
    assert len(fake_client.calls) == 1


def test_get_embedder_uses_gemini_settings() -> None:
    try:
        reset_embedder()
        cfg = Settings(
            gemini_embedding_model="gemini-embedding-001",
            embedding_output_dim=768,
            embedding_batch_size=8,
        )
        embedder = get_embedder(cfg)
        assert embedder.model_name == "gemini-embedding-001"
        assert embedder.expected_dim == 768
        assert embedder.batch_size == 8
    finally:
        reset_embedder()
