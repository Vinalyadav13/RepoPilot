"""Unit tests for lazy-loaded CPU embedding service (mocked model)."""

from __future__ import annotations

import pytest

from app.core.errors import RepoPilotError
from app.services.embedder import EMBEDDING_DIMENSION, Embedder


class _FakeModel:
    def __init__(self, *, dim: int = EMBEDDING_DIMENSION, fail_on_call: int | None = None) -> None:
        self.dim = dim
        self.fail_on_call = fail_on_call
        self.calls: list[dict] = []

    def encode(
        self,
        batch: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        show_progress_bar: bool,
        convert_to_numpy: bool,
    ) -> list[list[float]]:
        call_num = len(self.calls) + 1
        self.calls.append(
            {
                "len": len(batch),
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        if self.fail_on_call == call_num:
            raise RuntimeError("boom during encode")
        return [[0.5] * self.dim for _ in batch]


def test_lazy_load_and_reuse_across_calls() -> None:
    load_count = 0
    fake_model = _FakeModel()

    def loader(_name: str) -> _FakeModel:
        nonlocal load_count
        load_count += 1
        return fake_model

    embedder = Embedder(batch_size=16, model_loader=loader)
    assert embedder.is_loaded is False
    assert load_count == 0

    # Empty input must not trigger model load.
    assert embedder.embed_texts([]) == []
    assert embedder.is_loaded is False
    assert load_count == 0

    v1 = embedder.embed_texts(["hello", "world"])
    assert embedder.is_loaded is True
    assert load_count == 1
    assert len(v1) == 2
    assert len(v1[0]) == EMBEDDING_DIMENSION

    v2 = embedder.embed_query("search term")
    assert load_count == 1  # reused, not reloaded
    assert len(v2) == EMBEDDING_DIMENSION


def test_batch_processing_respects_batch_size_and_normalization() -> None:
    fake_model = _FakeModel()
    embedder = Embedder(
        batch_size=16,
        normalize_embeddings=True,
        model_loader=lambda _n: fake_model,
    )

    texts = [f"chunk {i}" for i in range(40)]
    vectors = embedder.embed_texts(texts)

    assert len(vectors) == 40
    assert [c["len"] for c in fake_model.calls] == [16, 16, 8]
    assert all(c["batch_size"] == 16 for c in fake_model.calls)
    assert all(c["normalize_embeddings"] is True for c in fake_model.calls)


def test_dimension_mismatch_raises_domain_error() -> None:
    wrong_dim_model = _FakeModel(dim=128)
    embedder = Embedder(model_loader=lambda _n: wrong_dim_model)

    with pytest.raises(RepoPilotError) as exc_info:
        embedder.embed_texts(["hello"])
    assert exc_info.value.error_code == "EMBEDDING_DIMENSION_MISMATCH"


def test_model_load_failure_handled_gracefully() -> None:
    def failing_loader(_name: str) -> _FakeModel:
        raise OSError("disk full")

    embedder = Embedder(model_loader=failing_loader)
    with pytest.raises(RepoPilotError) as exc_info:
        embedder.embed_texts(["hello"])
    assert exc_info.value.error_code == "EMBEDDING_MODEL_ERROR"
    assert embedder.is_loaded is False


def test_encode_failure_handled_gracefully() -> None:
    fake_model = _FakeModel(fail_on_call=2)
    embedder = Embedder(batch_size=2, model_loader=lambda _n: fake_model)

    with pytest.raises(RepoPilotError) as exc_info:
        embedder.embed_texts(["a", "b", "c", "d"])
    assert exc_info.value.error_code == "EMBEDDING_ERROR"


def test_empty_query_rejected() -> None:
    embedder = Embedder(model_loader=lambda _n: _FakeModel())
    with pytest.raises(RepoPilotError) as exc_info:
        embedder.embed_query("   ")
    assert exc_info.value.error_code == "VALIDATION_ERROR"
