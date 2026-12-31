"""Tests for SQLite migration, conversation storage, isolation, and continuity."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.errors import (
    DatabaseError,
    GeminiRateLimitError,
    InvalidMessageIdError,
    InvalidSessionIdError,
    MessageNotFoundError,
    RepoNotFoundError,
)
from app.db.repository import (
    create_repository,
    get_message_by_id,
    list_messages_for_repo,
    mark_repository_ready,
    save_conversation_exchange,
    update_repository_fields,
)
from app.db.sqlite import get_connection, init_db
from app.services.chunker import CodeChunk
from app.services.conversation_service import ConversationService
from app.services.embedder import EMBEDDING_DIMENSION, Embedder
from app.services.rag_service import RAGService, build_history_context
from app.services.retrieval import RetrievalService
from app.services.vector_store import VectorStore

COMMIT_SHA = "a" * 40


class _FakeEmbedClient:
    def __init__(self) -> None:
        self.models = self

    def embed_content(self, *, contents: list[str], **_kwargs) -> object:
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1))
                for _ in contents
            ]
        )


class _FakeGemini:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.model_name = "gemini-3.5-flash-lite"
        self.calls: list[dict] = []

    def generate_response(self, *, system_instruction: str, question: str, context: str) -> str:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "question": question,
                "context": context,
            }
        )
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _seed_repo(settings: Settings, store: VectorStore, repo_id: str, commit_sha: str = COMMIT_SHA) -> None:
    create_repository(
        settings.sqlite_db_path,
        repo_id=repo_id,
        repo_url=f"https://github.com/octocat/{repo_id}",
        owner="octocat",
        name=repo_id,
    )
    update_repository_fields(settings.sqlite_db_path, repo_id, commit_sha=commit_sha)
    mark_repository_ready(
        settings.sqlite_db_path,
        repo_id,
        file_count=1,
        chunk_count=1,
        skipped_file_count=0,
        file_tree_text="app.py",
    )
    store.upsert_chunks(
        repo_id,
        [
            CodeChunk(
                chunk_id=f"{repo_id}_c0",
                repo_id=repo_id,
                file_path="app.py",
                language="python",
                symbol_name="validate",
                symbol_type="function",
                start_line=10,
                end_line=20,
                chunk_index=0,
                content="def validate(data):\n    return isinstance(data, dict)",
            )
        ],
        [[1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)],
    )


def test_legacy_sqlite_schema_migrates_safely(tmp_path: Path) -> None:
    db_path = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE repositories (
                id TEXT PRIMARY KEY,
                repo_url TEXT NOT NULL UNIQUE,
                owner TEXT NOT NULL,
                name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                repo_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (repo_id) REFERENCES repositories (id) ON DELETE CASCADE
            );
            CREATE TABLE citations (
                id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL,
                citation_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                symbol_name TEXT,
                language TEXT,
                score REAL,
                snippet TEXT NOT NULL,
                github_url TEXT NOT NULL,
                FOREIGN KEY (message_id) REFERENCES messages (id) ON DELETE CASCADE
            );
            INSERT INTO repositories (id, repo_url, owner, name, status)
            VALUES ('r1', 'https://github.com/o/r1', 'o', 'r1', 'ready');
            INSERT INTO messages (id, repo_id, role, content)
            VALUES ('m1', 'r1', 'user', 'old question');
            """
        )
        conn.commit()
    finally:
        conn.close()

    # Run init_db twice to verify idempotent migration.
    init_db(db_path)
    init_db(db_path)

    conn = get_connection(db_path)
    try:
        msg_cols = {r["name"] for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
        cit_cols = {r["name"] for r in conn.execute("PRAGMA table_info(citations)").fetchall()}
        old_msg = conn.execute("SELECT * FROM messages WHERE id='m1'").fetchone()
    finally:
        conn.close()

    assert {"session_id", "commit_sha", "grounded", "model"}.issubset(msg_cols)
    assert "distance" in cit_cols
    assert old_msg["content"] == "old question"
    assert old_msg["session_id"] == "default"


def test_save_transaction_rolls_back_on_citation_failure(tmp_path: Path) -> None:
    db_path = str(tmp_path / "tx.db")
    init_db(db_path)
    create_repository(db_path, repo_id="r1", repo_url="https://github.com/o/r1", owner="o", name="r1")

    # Missing required 'url' triggers failure inside transaction? No, pass invalid int to cause sqlite error or duplicate pk.
    with pytest.raises(DatabaseError):
        save_conversation_exchange(
            db_path,
            repo_id="r1",
            session_id="default",
            commit_sha=COMMIT_SHA,
            question="Q?",
            answer="A [S1].",
            citations=[
                {
                    "source_id": "S1",
                    "file_path": "a.py",
                    "start_line": 1,
                    "end_line": 2,
                    "symbol_name": "f",
                    "language": "python",
                    "similarity": 0.9,
                    "distance": 0.1,
                    "snippet": "def f(): pass",
                    "url": None,  # violates NOT NULL github_url -> rolls back!
                }
            ],
            grounded=True,
            model="gemini-3.5-flash-lite",
        )

    messages, total = list_messages_for_repo(db_path, "r1")
    assert total == 0
    assert messages == []


def test_duplicate_message_id_rejected_and_rolled_back(tmp_path: Path) -> None:
    db_path = str(tmp_path / "dup.db")
    init_db(db_path)
    create_repository(db_path, repo_id="r1", repo_url="https://github.com/o/r1", owner="o", name="r1")

    save_conversation_exchange(
        db_path,
        repo_id="r1",
        session_id="s1",
        commit_sha=COMMIT_SHA,
        question="First",
        answer="Ans1",
        citations=[],
        grounded=False,
        model=None,
        user_message_id="u_fixed",
        assistant_message_id="a_fixed",
    )
    with pytest.raises(DatabaseError):
        save_conversation_exchange(
            db_path,
            repo_id="r1",
            session_id="s1",
            commit_sha=COMMIT_SHA,
            question="Dup",
            answer="AnsDup",
            citations=[],
            grounded=False,
            model=None,
            user_message_id="u_fixed",
            assistant_message_id="a_other",
        )

    messages, total = list_messages_for_repo(db_path, "r1")
    assert total == 2
    assert [m["content"] for m in messages] == ["First", "Ans1"]


def test_history_order_cross_repo_isolation_and_continuity(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_db_path=str(tmp_path / "conv.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
        max_history_messages=2,  # limit history sent to Gemini to latest 2 messages
    )
    init_db(settings.sqlite_db_path)
    store = VectorStore(settings.chroma_persist_dir)
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeEmbedClient(),
    )
    gemini = _FakeGemini(
        [
            "Turn 1 answer [S1].",
            "Turn 2 answer [S1].",
            "Turn 3 answer [S1].",
            "Repo B answer [S1].",
        ]
    )
    retrieval = RetrievalService(settings=settings, embedder=embedder, vector_store=store)
    rag = RAGService(settings=settings, retrieval_service=retrieval, gemini_service=gemini)
    conv = ConversationService(settings=settings, rag_service=rag)

    try:
        _seed_repo(settings, store, "repo_a")
        _seed_repo(settings, store, "repo_b")

        r1 = conv.ask_and_persist("repo_a", "Question 1?", session_id="sess_1")
        r2 = conv.ask_and_persist("repo_a", "Question 2?", session_id="sess_1")
        r3 = conv.ask_and_persist("repo_a", "Question 3?", session_id="sess_1")
        rb = conv.ask_and_persist("repo_b", "Repo B question?", session_id="sess_1")

        # Turn 1 had no history block.
        assert "<conversation_history>" not in gemini.calls[0]["context"]
        # Turn 2 included Turn 1, with old [S1] stripped.
        assert "Question 1?" in gemini.calls[1]["context"]
        assert "Turn 1 answer" in gemini.calls[1]["context"]
        assert "Turn 1 answer [S1]" not in gemini.calls[1]["context"]
        # Turn 3 limited to latest 2 messages (Turn 2 only, Turn 1 excluded).
        assert "Question 2?" in gemini.calls[2]["context"]
        assert "Question 1?" not in gemini.calls[2]["context"]
        # Repo B with same session_id MUST NOT receive Repo A history.
        assert "<conversation_history>" not in gemini.calls[3]["context"]
        assert "Question 2?" not in gemini.calls[3]["context"]

        # Chronological history strictly scoped to repo_a.
        hist_a = conv.get_history("repo_a", session_id="sess_1")
        assert hist_a.total == 6
        assert [m.role for m in hist_a.messages] == [
            "user", "assistant", "user", "assistant", "user", "assistant"
        ]
        assert hist_a.messages[1].citations[0].source_id == "S1"
        assert hist_a.messages[1].citations[0].snippet.startswith("def validate")
        assert hist_a.messages[1].commit_sha == COMMIT_SHA

        # Pagination works.
        page = conv.get_history("repo_a", limit=2, offset=2)
        assert page.total == 6
        assert [m.content for m in page.messages] == ["Question 2?", "Turn 2 answer [S1]."]

        # Single message lookup + cross-repo denial.
        msg = conv.get_message("repo_a", r1.assistant_message_id)
        assert msg.id == r1.assistant_message_id
        assert msg.citations[0].file_path == "app.py"
        with pytest.raises(MessageNotFoundError):
            conv.get_message("repo_b", r1.assistant_message_id)
        with pytest.raises(MessageNotFoundError):
            conv.get_message("repo_a", rb.assistant_message_id)
        with pytest.raises(InvalidMessageIdError):
            conv.get_message("repo_a", "../bad")
        with pytest.raises(InvalidSessionIdError):
            conv.get_history("repo_a", session_id="bad session!")
        with pytest.raises(RepoNotFoundError):
            conv.get_history("no_such_repo")
        assert r2.assistant_message_id != r3.assistant_message_id
    finally:
        store.close()


def test_failed_gemini_call_saves_no_messages(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_db_path=str(tmp_path / "fail.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        temp_dir=str(tmp_path / "tmp"),
    )
    init_db(settings.sqlite_db_path)
    store = VectorStore(settings.chroma_persist_dir)
    embedder = Embedder(
        api_key="AIzaFakeKeyForUnitTest1234567890",
        client_factory=lambda _k, _t: _FakeEmbedClient(),
    )
    gemini = _FakeGemini([GeminiRateLimitError("Rate limit hit")])
    retrieval = RetrievalService(settings=settings, embedder=embedder, vector_store=store)
    rag = RAGService(settings=settings, retrieval_service=retrieval, gemini_service=gemini)
    conv = ConversationService(settings=settings, rag_service=rag)

    try:
        _seed_repo(settings, store, "r_fail")
        with pytest.raises(GeminiRateLimitError):
            conv.ask_and_persist("r_fail", "Will this save?")
        hist = conv.get_history("r_fail")
        assert hist.total == 0
        assert hist.messages == []
    finally:
        store.close()


def test_build_history_context_truncates_oldest_first() -> None:
    msgs = [
        {"role": "user", "content": "oldest " + ("x" * 100)},
        {"role": "assistant", "content": "newest answer [S2]."},
    ]
    ctx = build_history_context(msgs, max_chars=80)
    assert "newest answer" in ctx
    assert "[S2]" not in ctx
    assert "oldest" not in ctx
    assert get_message_by_id is not None
