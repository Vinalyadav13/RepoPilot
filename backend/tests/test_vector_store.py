"""Integration tests for persistent ChromaDB VectorStore and cosine distance."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.errors import RepoPilotError
from app.services.chunker import CodeChunk
from app.services.vector_store import (
    VectorStore,
    collection_name_for_repo,
    distance_to_similarity,
)


def _chunk(repo_id: str, idx: int, content: str, path: str = "app.py") -> CodeChunk:
    return CodeChunk(
        chunk_id=f"{repo_id}_c{idx}",
        repo_id=repo_id,
        file_path=path,
        language="python",
        symbol_name=f"fn_{idx}",
        symbol_type="function",
        start_line=idx * 10 + 1,
        end_line=idx * 10 + 5,
        chunk_index=idx,
        content=content,
    )


def test_distance_to_similarity_conversion() -> None:
    assert distance_to_similarity(0.0) == 1.0
    assert distance_to_similarity(0.25) == 0.75
    assert distance_to_similarity(1.0) == 0.0
    assert distance_to_similarity(2.0) == -1.0


def test_collection_name_sanitization() -> None:
    name = collection_name_for_repo("repo/123 test!")
    assert name.startswith("repopilot_")
    assert "/" not in name
    assert " " not in name


def test_known_vectors_cosine_distance_ordering_and_threshold(tmp_path: Path) -> None:
    store = VectorStore(str(tmp_path / "chroma"))
    try:
        repo_id = "cosine1"
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        chunks = [
            _chunk(repo_id, 0, "identical"),
            _chunk(repo_id, 1, "forty_five_deg"),
            _chunk(repo_id, 2, "orthogonal"),
            _chunk(repo_id, 3, "opposite"),
        ]
        vectors = [
            [1.0, 0.0, 0.0, 0.0],              # distance ~ 0.0, similarity ~ 1.0
            [inv_sqrt2, inv_sqrt2, 0.0, 0.0],  # distance ~ 0.2929, similarity ~ 0.7071
            [0.0, 1.0, 0.0, 0.0],              # distance ~ 1.0, similarity ~ 0.0
            [-1.0, 0.0, 0.0, 0.0],             # distance ~ 2.0, similarity ~ -1.0
        ]

        stored = store.upsert_chunks(repo_id, chunks, vectors)
        assert stored == 4

        # Verify explicit cosine space configuration.
        col = store.get_or_create_collection(repo_id)
        assert col.metadata.get("hnsw:space") == "cosine"

        # Query with no threshold filtering to verify all 4 distances and order.
        all_hits = store.query(repo_id, [1.0, 0.0, 0.0, 0.0], top_k=4, max_distance=2.1)
        assert [h.content for h in all_hits] == [
            "identical",
            "forty_five_deg",
            "orthogonal",
            "opposite",
        ]
        assert all_hits[0].distance == pytest.approx(0.0, abs=1e-4)
        assert all_hits[0].similarity == pytest.approx(1.0, abs=1e-4)

        expected_45_dist = 1.0 - inv_sqrt2
        assert all_hits[1].distance == pytest.approx(expected_45_dist, abs=1e-3)
        assert all_hits[1].similarity == pytest.approx(inv_sqrt2, abs=1e-3)

        assert all_hits[2].distance == pytest.approx(1.0, abs=1e-4)
        assert all_hits[2].similarity == pytest.approx(0.0, abs=1e-4)

        assert all_hits[3].distance == pytest.approx(2.0, abs=1e-4)
        assert all_hits[3].similarity == pytest.approx(-1.0, abs=1e-4)

        # Verify default architecture threshold (max_distance=0.75 <-> similarity>=0.25).
        filtered = store.query(repo_id, [1.0, 0.0, 0.0, 0.0], top_k=4, max_distance=0.75)
        assert [h.content for h in filtered] == ["identical", "forty_five_deg"]
        assert all(h.distance <= 0.75 for h in filtered)
        assert all(h.similarity >= 0.25 for h in filtered)
    finally:
        store.close()


def test_persistence_across_client_recreation(tmp_path: Path) -> None:
    persist_dir = str(tmp_path / "chroma_persist")
    repo_id = "persist1"

    store1 = VectorStore(persist_dir)
    chunks = [_chunk(repo_id, 0, "def saved(): return 42", path="saved.py")]
    vec = [1.0, 0.0, 0.0]
    store1.upsert_chunks(repo_id, chunks, [vec])
    assert store1.count(repo_id) == 1
    store1.close()

    # True cold reopen in a fresh Python subprocess (zero shared ChromaDB cache).
    backend_dir = Path(__file__).resolve().parents[1]
    script = (
        f"import sys; sys.path.insert(0, {str(backend_dir)!r}); "
        "from app.services.vector_store import VectorStore; "
        f"s = VectorStore({persist_dir!r}); "
        f"assert s.count({repo_id!r}) == 1; "
        f"h = s.query({repo_id!r}, [1.0, 0.0, 0.0], top_k=1, max_distance=0.75); "
        "assert len(h) == 1 and h[0].metadata['file_path'] == 'saved.py'; "
        "print('SUBPROCESS_PERSIST_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SUBPROCESS_PERSIST_OK" in proc.stdout

    # Recreate a brand-new VectorStore client against the same folder.
    store2 = VectorStore(persist_dir)
    try:
        assert store2.collection_exists(repo_id) is True
        assert store2.count(repo_id) == 1
        hits = store2.query(repo_id, vec, top_k=1, max_distance=0.75)
        assert len(hits) == 1
        assert hits[0].content == "def saved(): return 42"
        assert hits[0].metadata["file_path"] == "saved.py"
        assert hits[0].metadata["start_line"] == 1
        assert hits[0].metadata["end_line"] == 5

        assert store2.delete_collection(repo_id) is True
        assert store2.collection_exists(repo_id) is False
        assert store2.count(repo_id) == 0
        assert store2.delete_collection(repo_id) is False
    finally:
        store2.close()


def test_mismatched_lengths_and_missing_collection(tmp_path: Path) -> None:
    store = VectorStore(str(tmp_path / "chroma_err"))
    try:
        assert store.query("does_not_exist", [1.0, 0.0], top_k=5) == []
        with pytest.raises(RepoPilotError) as exc_info:
            store.upsert_chunks("r1", [_chunk("r1", 0, "x")], [[1.0], [2.0]])
        assert exc_info.value.error_code == "VECTOR_STORE_ERROR"
    finally:
        store.close()


def test_delete_collection_distinguishes_missing_from_real_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = VectorStore(str(tmp_path / "chroma_del_err"))
    try:
        # Missing collection returns False cleanly.
        assert store.delete_collection("missing_repo") is False

        # Actual backend error during delete raises RepoPilotError instead of returning False.
        client = store._get_client()

        def _boom_delete(name: str) -> None:
            raise RuntimeError(f"disk error deleting {name}")

        monkeypatch.setattr(client, "delete_collection", _boom_delete)
        with pytest.raises(RepoPilotError) as exc_info:
            store.delete_collection("broken_repo")
        assert exc_info.value.error_code == "VECTOR_STORE_ERROR"
    finally:
        store.close()
