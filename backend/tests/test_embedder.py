"""Unit tests for Gemini-only embedding service (mocked google-genai client)."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.errors import (
    GeminiConfigError,
    GeminiQuotaError,
    GeminiRateLimitError,
    GeminiServiceError,
    RepoPilotError,
)
from app.services.embedder import (
    DEFAULT_EMBEDDING_BATCH_DELAY_SECONDS,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_MAX_RPM,
    DEFAULT_EMBEDDING_MAX_TPM,
    DEFAULT_GEMINI_EMBEDDING_DIM,
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
    Embedder,
    estimate_tokens,
    get_embedder,
    reset_embedder,
)


class _FakeAPIError(Exception):
    def __init__(
        self,
        code: int,
        message: str = "",
        *,
        headers: dict[str, str] | None = None,
        response_json: dict | None = None,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.headers = headers
        self.response_json = response_json
        self.details = details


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
    assert DEFAULT_EMBEDDING_BATCH_SIZE == 4
    assert DEFAULT_EMBEDDING_BATCH_DELAY_SECONDS == 5.0
    assert DEFAULT_EMBEDDING_MAX_RPM == 60
    assert DEFAULT_EMBEDDING_MAX_TPM == 20000
    cfg = Settings()
    assert cfg.embedding_batch_size == 4
    assert cfg.embedding_batch_delay_seconds == 5.0
    assert cfg.embedding_max_rpm == 60
    assert cfg.embedding_max_tpm == 20000


def test_gemini_lazy_load_reuse_batching_task_types_and_normalization() -> None:
    fake_client = _FakeGeminiClient(dim=768, fill_value=2.0)
    created: list[tuple[str, float]] = []

    def factory(key: str, timeout: float) -> _FakeGeminiClient:
        created.append((key, timeout))
        return fake_client

    embedder = Embedder(
        model_name=DEFAULT_GEMINI_EMBEDDING_MODEL,
        batch_size=16,
        batch_delay_seconds=0.0,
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
    clock = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    ok_response = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)])
    fake_client = _FakeGeminiClient(
        outcomes=[_FakeAPIError(429, "Too many requests"), ok_response]
    )
    embedder = Embedder(
        expected_dim=768,
        batch_delay_seconds=0.0,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=2,
        base_backoff_seconds=0.5,
        client_factory=lambda _k, _t: fake_client,
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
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
        batch_delay_seconds=0.0,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=1,
        base_backoff_seconds=0.1,
        client_factory=lambda _k, _t: exhaust_client,
        sleep_fn=lambda _d: None,
        monotonic_fn=lambda: clock[0],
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


def test_batch_pacing_sleeps_between_successful_batches_only() -> None:
    clock = [100.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    fake_client = _FakeGeminiClient(dim=768, fill_value=1.0)
    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=5.0,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: fake_client,
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    # 10 chunks -> batches of [4, 4, 2] -> 2 inter-batch delays (none after last).
    texts = [f"chunk {i}" for i in range(10)]
    vecs = embedder.embed_texts(texts)
    assert len(vecs) == 10
    assert [len(c["contents"]) for c in fake_client.calls] == [4, 4, 2]
    assert sleeps == [5.0, 5.0]

    # A subsequent immediate request still honors the shared throttle slot.
    sleeps.clear()
    embedder.embed_texts(["a", "b"])
    assert sleeps == [5.0]


def test_concurrent_calls_are_spaced_by_shared_monotonic_throttle() -> None:
    lock = threading.Lock()
    clock = [10.0]
    call_times: list[float] = []
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        with lock:
            return clock[0]

    def fake_sleep(seconds: float) -> None:
        with lock:
            sleeps.append(seconds)

    class _RecordingClient:
        def __init__(self) -> None:
            self.models = self

        def embed_content(self, *, model: str, contents: list[str], config) -> object:
            with lock:
                call_times.append(clock[0])
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in contents]
            )

    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=5.0,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _RecordingClient(),
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )

    barrier = threading.Barrier(4)
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            barrier.wait()
            embedder.embed_query(f"query {idx}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    # Four concurrent calls reserve slots at t=10, 15, 20, 25 -> sleeps [5, 10, 15].
    assert sorted(sleeps) == [5.0, 10.0, 15.0]


def test_retries_pass_through_shared_throttle() -> None:
    clock = [50.0]
    sleeps: list[float] = []
    attempt_times: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    class _FlakyClient:
        def __init__(self) -> None:
            self.models = self
            self.count = 0

        def embed_content(self, *, model: str, contents: list[str], config) -> object:
            attempt_times.append(clock[0])
            self.count += 1
            if self.count == 1:
                raise _FakeAPIError(429, "Too many requests")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in contents]
            )

    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=5.0,
        base_backoff_seconds=1.0,
        max_retries=2,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FlakyClient(),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    vecs = embedder.embed_texts(["chunk"])
    assert len(vecs) == 1
    assert attempt_times == [50.0, 55.0]
    assert sleeps == [5.0]


def test_temporary_429_exponential_backoff_and_retry_hints() -> None:
    # Exponential backoff when no retry hint is present.
    clock = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    ok_response = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)])
    backoff_client = _FakeGeminiClient(
        outcomes=[
            _FakeAPIError(429, "Too many requests"),
            _FakeAPIError(429, "Too many requests"),
            ok_response,
        ]
    )
    embedder = Embedder(
        expected_dim=768,
        batch_delay_seconds=0.0,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=2,
        base_backoff_seconds=1.0,
        client_factory=lambda _k, _t: backoff_client,
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    assert len(embedder.embed_texts(["chunk"])) == 1
    assert len(backoff_client.calls) == 3
    assert sleeps == [1.0, 2.0]

    # Respects Retry-After header when present.
    sleeps.clear()
    header_client = _FakeGeminiClient(
        outcomes=[
            _FakeAPIError(429, "Too many requests", headers={"Retry-After": "5"}),
            ok_response,
        ]
    )
    header_embedder = Embedder(
        expected_dim=768,
        batch_delay_seconds=0.0,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=2,
        base_backoff_seconds=1.0,
        client_factory=lambda _k, _t: header_client,
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    assert len(header_embedder.embed_texts(["chunk"])) == 1
    assert sleeps == [5.0]

    # Respects Google RPC RetryInfo.retryDelay in response_json.
    sleeps.clear()
    rpc_client = _FakeGeminiClient(
        outcomes=[
            _FakeAPIError(
                429,
                "RESOURCE_EXHAUSTED",
                response_json={
                    "error": {
                        "details": [
                            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7.5s"}
                        ]
                    }
                },
            ),
            ok_response,
        ]
    )
    rpc_embedder = Embedder(
        expected_dim=768,
        batch_delay_seconds=0.0,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=2,
        base_backoff_seconds=1.0,
        client_factory=lambda _k, _t: rpc_client,
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    assert len(rpc_embedder.embed_texts(["chunk"])) == 1
    assert sleeps == [7.5]


def test_permanent_daily_quota_exhaustion_is_not_retried() -> None:
    sleeps: list[float] = []
    quota_client = _FakeGeminiClient(
        outcomes=[
            _FakeAPIError(
                429,
                "Quota exceeded for metric: embed_content_requests per day",
                headers={"Retry-After": "60"},
            )
        ]
    )
    embedder = Embedder(
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        max_retries=3,
        base_backoff_seconds=1.0,
        client_factory=lambda _k, _t: quota_client,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(GeminiQuotaError):
        embedder.embed_texts(["chunk"])
    assert len(quota_client.calls) == 1
    assert sleeps == []


def test_get_embedder_uses_gemini_settings() -> None:
    try:
        reset_embedder()
        cfg = Settings(
            gemini_embedding_model="gemini-embedding-001",
            embedding_output_dim=768,
            embedding_batch_size=8,
            embedding_batch_delay_seconds=3.5,
            embedding_max_rpm=45,
            embedding_max_tpm=15000,
        )
        embedder = get_embedder(cfg)
        assert embedder.model_name == "gemini-embedding-001"
        assert embedder.expected_dim == 768
        assert embedder.batch_size == 8
        assert embedder.batch_delay_seconds == 3.5
        assert embedder.max_requests_per_minute == 45
        assert embedder.max_tokens_per_minute == 15000
    finally:
        reset_embedder()


def test_estimate_tokens_is_conservative() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcd") == 2
    assert estimate_tokens("x" * 300) == 100


def test_dynamic_batch_splitting_respects_token_budget() -> None:
    fake_client = _FakeGeminiClient(dim=768, fill_value=1.0)
    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=0.0,
        max_tokens_per_minute=20000,
        max_batch_tokens=200,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: fake_client,
    )
    # Each text is 300 chars -> ~100 tokens; max_batch_tokens=200 -> batches of [2, 2, 1].
    texts = ["x" * 300 for _ in range(5)]
    vecs = embedder.embed_texts(texts)
    assert len(vecs) == 5
    assert [len(c["contents"]) for c in fake_client.calls] == [2, 2, 1]

    # Single oversized text (> max_batch_tokens) still executes alone without looping.
    fake_client.calls.clear()
    embedder.embed_texts(["y" * 900, "z" * 30])
    assert [len(c["contents"]) for c in fake_client.calls] == [1, 1]


def test_rolling_rpm_counts_api_calls_not_batch_items() -> None:
    clock = [0.0]
    call_times: list[float] = []

    def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    class _RecordingClient:
        def __init__(self) -> None:
            self.models = self

        def embed_content(self, *, model: str, contents: list[str], config) -> object:
            call_times.append(clock[0])
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in contents]
            )

    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=0.0,
        max_requests_per_minute=2,
        max_tokens_per_minute=20000,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _RecordingClient(),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    # 12 tiny items -> 3 API calls of 4 items each.
    # RPM=2 allows call 1 (t=0) and call 2 (t=0) despite 8 items total; call 3 waits until t=60.
    vecs = embedder.embed_texts(["a"] * 12)
    assert len(vecs) == 12
    assert call_times == [0.0, 0.0, 60.0]


def test_rolling_tpm_waits_for_60s_window_to_free_tokens() -> None:
    clock = [10.0]
    call_times: list[float] = []

    def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    class _RecordingClient:
        def __init__(self) -> None:
            self.models = self

        def embed_content(self, *, model: str, contents: list[str], config) -> object:
            call_times.append(clock[0])
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in contents]
            )

    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=5.0,
        max_requests_per_minute=60,
        max_tokens_per_minute=250,
        max_batch_tokens=200,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _RecordingClient(),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    # 3 chunks of 450 chars (~150 tokens each) -> 3 separate calls.
    # Call 1 at t=10 (150 tok). Call 2 cannot fit (150+150 > 250) -> waits until t=70.
    # Call 3 waits until t=130.
    embedder.embed_texts(["x" * 450] * 3)
    assert call_times == [10.0, 70.0, 130.0]


def test_concurrent_calls_respect_rolling_tpm_limit() -> None:
    lock = threading.Lock()
    clock = [0.0]
    scheduled_sleeps: list[float] = []

    def fake_monotonic() -> float:
        with lock:
            return clock[0]

    def fake_sleep(seconds: float) -> None:
        with lock:
            scheduled_sleeps.append(seconds)

    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=0.0,
        max_requests_per_minute=60,
        max_tokens_per_minute=200,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeGeminiClient(dim=768, fill_value=1.0),
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )

    barrier = threading.Barrier(3)
    errors: list[Exception] = []

    def worker(_idx: int) -> None:
        try:
            barrier.wait()
            # 300 chars -> ~100 tokens each; TPM=200 allows 2 at t=0, 3rd waits 60s.
            embedder.embed_query("q" * 300)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert sorted(scheduled_sleeps) == [60.0]


def test_retries_consume_rpm_and_tpm_budget() -> None:
    clock = [0.0]
    attempt_times: list[float] = []

    def fake_sleep(seconds: float) -> None:
        clock[0] += seconds

    class _FlakyClient:
        def __init__(self) -> None:
            self.models = self
            self.count = 0

        def embed_content(self, *, model: str, contents: list[str], config) -> object:
            attempt_times.append(clock[0])
            self.count += 1
            if self.count == 1:
                raise _FakeAPIError(429, "Too many requests")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0] * 768) for _ in contents]
            )

    embedder = Embedder(
        batch_size=4,
        batch_delay_seconds=5.0,
        max_requests_per_minute=60,
        max_tokens_per_minute=200,
        base_backoff_seconds=1.0,
        max_retries=2,
        expected_dim=768,
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FlakyClient(),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    # Attempt 1 at t=0 (~150 tokens) fails 429; retry must wait until window frees at t=60.
    vecs = embedder.embed_texts(["x" * 450])
    assert len(vecs) == 1
    assert attempt_times == [0.0, 60.0]
