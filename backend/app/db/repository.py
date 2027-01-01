"""Plain sqlite3 CRUD repository for RepoPilot metadata and conversations (no ORM)."""

from __future__ import annotations

import sqlite3
import uuid
from typing import Any

from app.core.errors import DatabaseError
from app.core.logging import get_logger
from app.db.sqlite import IN_PROGRESS_STATUSES, get_connection

logger = get_logger(__name__)

_UPDATABLE_COLUMNS = frozenset(
    {
        "default_branch",
        "commit_sha",
        "description",
        "primary_language",
        "status",
        "file_count",
        "chunk_count",
        "total_chunks",
        "embedded_chunks",
        "skipped_file_count",
        "indexing_fingerprint",
        "error_message",
        "overview_json",
        "file_tree_text",
    }
)


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return dict(row)


def create_repository(
    db_path: str,
    *,
    repo_id: str,
    repo_url: str,
    owner: str,
    name: str,
) -> dict[str, Any]:
    """Insert a new repository record in pending status."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO repositories (id, repo_url, owner, name, status)
            VALUES (?, ?, ?, ?, 'pending')
            """,
            (repo_id, repo_url, owner, name),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM repositories WHERE id = ?",
            (repo_id,),
        ).fetchone()
        assert row is not None
        return dict(row)
    finally:
        conn.close()


def get_repository_by_id(db_path: str, repo_id: str) -> dict[str, Any] | None:
    """Fetch a single repository by its ID."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM repositories WHERE id = ?",
            (repo_id,),
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def get_repository_by_url(db_path: str, repo_url: str) -> dict[str, Any] | None:
    """Fetch a single repository by canonical GitHub URL."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM repositories WHERE repo_url = ?",
            (repo_url,),
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def list_repositories(db_path: str) -> list[dict[str, Any]]:
    """Return all repositories ordered newest first."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM repositories ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def reset_repository_for_reindex(
    db_path: str,
    repo_id: str,
    *,
    preserve_progress: bool = False,
    require_not_in_progress: bool = False,
) -> dict[str, Any] | None:
    """Reset repository status before re-indexing or resuming a failed job.

    When preserve_progress=True (retry without explicit reindex), commit_sha,
    indexing_fingerprint, total_chunks, and embedded_chunks are kept so
    IngestionService can verify compatibility and resume missing chunks safely.

    When require_not_in_progress=True, the UPDATE atomically succeeds only if
    the repository is not currently in an active ingestion status; returns None
    if another worker already claimed it.
    """
    where_clause = "id = ?"
    params: list[Any] = [repo_id]
    if require_not_in_progress:
        placeholders = ", ".join("?" for _ in IN_PROGRESS_STATUSES)
        where_clause += f" AND status NOT IN ({placeholders})"
        params.extend(IN_PROGRESS_STATUSES)

    conn = get_connection(db_path)
    try:
        if preserve_progress:
            cursor = conn.execute(
                f"""
                UPDATE repositories
                SET status = 'pending',
                    error_message = NULL,
                    updated_at = datetime('now')
                WHERE {where_clause}
                """,
                params,
            )
        else:
            cursor = conn.execute(
                f"""
                UPDATE repositories
                SET status = 'pending',
                    default_branch = NULL,
                    commit_sha = NULL,
                    description = NULL,
                    primary_language = NULL,
                    file_count = 0,
                    chunk_count = 0,
                    total_chunks = 0,
                    embedded_chunks = 0,
                    skipped_file_count = 0,
                    indexing_fingerprint = NULL,
                    error_message = NULL,
                    overview_json = NULL,
                    file_tree_text = NULL,
                    updated_at = datetime('now')
                WHERE {where_clause}
                """,
                params,
            )
        conn.commit()
        if require_not_in_progress and cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM repositories WHERE id = ?",
            (repo_id,),
        ).fetchone()
        return _row_to_dict(row)
    finally:
        conn.close()


def update_repository_fields(db_path: str, repo_id: str, **fields: Any) -> None:
    """Update an allowlisted subset of repository columns."""
    if not fields:
        return
    invalid = set(fields) - _UPDATABLE_COLUMNS
    if invalid:
        raise ValueError(f"Disallowed repository update columns: {sorted(invalid)}")

    assignments = ", ".join(f"{col} = ?" for col in fields)
    values = list(fields.values()) + [repo_id]
    conn = get_connection(db_path)
    try:
        conn.execute(
            f"UPDATE repositories SET {assignments}, updated_at = datetime('now') WHERE id = ?",
            values,
        )
        conn.commit()
    finally:
        conn.close()


def mark_repository_failed(
    db_path: str,
    repo_id: str,
    error_message: str,
    *,
    total_chunks: int | None = None,
    embedded_chunks: int | None = None,
) -> None:
    """Mark repository ingestion failed, optionally preserving embedding progress."""
    fields: dict[str, Any] = {
        "status": "failed",
        "file_count": 0,
        "chunk_count": 0,
        "total_chunks": 0 if total_chunks is None else total_chunks,
        "embedded_chunks": 0 if embedded_chunks is None else embedded_chunks,
        "error_message": error_message[:500],
    }
    update_repository_fields(db_path, repo_id, **fields)


def mark_repository_ready(
    db_path: str,
    repo_id: str,
    *,
    file_count: int,
    chunk_count: int,
    skipped_file_count: int,
    file_tree_text: str,
) -> None:
    """Mark repository ingestion complete with verified stats."""
    update_repository_fields(
        db_path,
        repo_id,
        status="ready",
        file_count=file_count,
        chunk_count=chunk_count,
        total_chunks=chunk_count,
        embedded_chunks=chunk_count,
        skipped_file_count=skipped_file_count,
        file_tree_text=file_tree_text,
        error_message=None,
    )


def save_repository_overview(db_path: str, repo_id: str, overview_json: str) -> None:
    """Persist validated repository overview JSON in repositories.overview_json."""
    try:
        update_repository_fields(db_path, repo_id, overview_json=overview_json)
    except sqlite3.Error as exc:
        logger.exception("Failed to save overview for %s: %s", repo_id, type(exc).__name__)
        raise DatabaseError("Failed to persist repository overview.") from exc


def clear_repository_overview(db_path: str, repo_id: str) -> None:
    """Invalidate any cached repository overview."""
    update_repository_fields(db_path, repo_id, overview_json=None)


def delete_repository(db_path: str, repo_id: str) -> bool:
    """Delete a repository (cascades messages and citations). Return True if deleted."""
    conn = get_connection(db_path)
    try:
        cursor = conn.execute("DELETE FROM repositories WHERE id = ?", (repo_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def save_conversation_exchange(
    db_path: str,
    *,
    repo_id: str,
    session_id: str,
    commit_sha: str | None,
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
    grounded: bool,
    model: str | None,
    user_message_id: str | None = None,
    assistant_message_id: str | None = None,
) -> tuple[str, str]:
    """Atomically store user question, assistant answer, and verified citations.

    Uses a single SQLite transaction so failures roll back completely and never
    leave partial or orphaned conversation records.
    """
    u_id = user_message_id or f"msg_{uuid.uuid4().hex[:12]}"
    a_id = assistant_message_id or f"msg_{uuid.uuid4().hex[:12]}"

    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN")
        conn.execute(
            """
            INSERT INTO messages (id, repo_id, session_id, role, content, commit_sha)
            VALUES (?, ?, ?, 'user', ?, ?)
            """,
            (u_id, repo_id, session_id, question, commit_sha),
        )
        conn.execute(
            """
            INSERT INTO messages (id, repo_id, session_id, role, content, commit_sha, grounded, model)
            VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?)
            """,
            (a_id, repo_id, session_id, answer, commit_sha, int(grounded), model),
        )
        for cit in citations:
            cit_pk = f"cit_{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO citations (
                    id, message_id, citation_id, file_path, start_line, end_line,
                    symbol_name, language, score, distance, snippet, github_url
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cit_pk,
                    a_id,
                    cit["source_id"],
                    cit["file_path"],
                    int(cit["start_line"]),
                    int(cit["end_line"]),
                    cit.get("symbol_name"),
                    cit.get("language"),
                    cit.get("similarity"),
                    cit.get("distance"),
                    str(cit.get("snippet") or "")[:1500],
                    cit["url"],
                ),
            )
        conn.commit()
        return u_id, a_id
    except sqlite3.Error as exc:
        conn.rollback()
        logger.exception("Failed saving conversation exchange for %s: %s", repo_id, type(exc).__name__)
        raise DatabaseError("Failed to persist conversation exchange.") from exc
    finally:
        conn.close()


def _load_citations_by_message_ids(
    conn: sqlite3.Connection,
    message_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    if not message_ids:
        return {}
    placeholders = ", ".join("?" for _ in message_ids)
    rows = conn.execute(
        f"""
        SELECT * FROM citations
        WHERE message_id IN ({placeholders})
        ORDER BY rowid ASC
        """,
        message_ids,
    ).fetchall()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        item = dict(row)
        grouped.setdefault(item["message_id"], []).append(item)
    return grouped


def _format_message_row(
    row: sqlite3.Row,
    citations: list[dict[str, Any]],
) -> dict[str, Any]:
    msg = dict(row)
    msg["grounded"] = None if msg.get("grounded") is None else bool(msg["grounded"])
    msg["citations"] = citations
    return msg


def list_messages_for_repo(
    db_path: str,
    repo_id: str,
    *,
    session_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Return chronological messages (with citations) strictly for one repository."""
    conn = get_connection(db_path)
    try:
        where_clause = "repo_id = ?"
        params: list[Any] = [repo_id]
        if session_id is not None:
            where_clause += " AND session_id = ?"
            params.append(session_id)

        total_row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM messages WHERE {where_clause}",
            params,
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = conn.execute(
            f"""
            SELECT * FROM messages
            WHERE {where_clause}
            ORDER BY created_at ASC, rowid ASC
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        ).fetchall()

        message_ids = [row["id"] for row in rows]
        citations_map = _load_citations_by_message_ids(conn, message_ids)
        messages = [_format_message_row(row, citations_map.get(row["id"], [])) for row in rows]
        return messages, total
    except sqlite3.Error as exc:
        logger.exception("Failed listing messages for %s: %s", repo_id, type(exc).__name__)
        raise DatabaseError("Failed to retrieve conversation history.") from exc
    finally:
        conn.close()


def get_message_by_id(
    db_path: str,
    repo_id: str,
    message_id: str,
) -> dict[str, Any] | None:
    """Fetch one message and its citations only if it belongs to repo_id."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM messages WHERE id = ? AND repo_id = ?",
            (message_id, repo_id),
        ).fetchone()
        if row is None:
            return None
        citations_map = _load_citations_by_message_ids(conn, [row["id"]])
        return _format_message_row(row, citations_map.get(row["id"], []))
    except sqlite3.Error as exc:
        logger.exception("Failed fetching message %s: %s", message_id, type(exc).__name__)
        raise DatabaseError("Failed to retrieve message.") from exc
    finally:
        conn.close()


def get_recent_session_messages(
    db_path: str,
    repo_id: str,
    session_id: str,
    *,
    max_messages: int = 6,
) -> list[dict[str, Any]]:
    """Return the latest N messages for (repo_id, session_id) in chronological order."""
    if max_messages <= 0:
        return []
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, role, content, commit_sha, created_at
            FROM messages
            WHERE repo_id = ? AND session_id = ?
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            (repo_id, session_id, max_messages),
        ).fetchall()
        # Reverse so oldest of the recent window comes first.
        return [dict(row) for row in reversed(rows)]
    except sqlite3.Error as exc:
        logger.exception("Failed loading recent history for %s: %s", repo_id, type(exc).__name__)
        raise DatabaseError("Failed to load conversation context.") from exc
    finally:
        conn.close()
