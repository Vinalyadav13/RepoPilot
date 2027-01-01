"""Plain sqlite3 database helper, schema init, and backward-compatible migrations."""

import sqlite3
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger(__name__)

IN_PROGRESS_STATUSES = ("pending", "fetching", "chunking", "embedding")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repositories (
    id TEXT PRIMARY KEY,
    repo_url TEXT NOT NULL UNIQUE,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    default_branch TEXT,
    commit_sha TEXT,
    description TEXT,
    primary_language TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    file_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    total_chunks INTEGER NOT NULL DEFAULT 0,
    embedded_chunks INTEGER NOT NULL DEFAULT 0,
    skipped_file_count INTEGER NOT NULL DEFAULT 0,
    indexing_fingerprint TEXT,
    error_message TEXT,
    overview_json TEXT,
    file_tree_text TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT 'default',
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    commit_sha TEXT,
    grounded INTEGER,
    model TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (repo_id) REFERENCES repositories (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_repo_id ON messages (repo_id, created_at);

CREATE TABLE IF NOT EXISTS citations (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL,
    citation_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    symbol_name TEXT,
    language TEXT,
    score REAL,
    distance REAL,
    snippet TEXT NOT NULL,
    github_url TEXT NOT NULL,
    FOREIGN KEY (message_id) REFERENCES messages (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_citations_message_id ON citations (message_id);
"""

_REPO_MIGRATIONS: list[tuple[str, str]] = [
    ("total_chunks", "INTEGER NOT NULL DEFAULT 0"),
    ("embedded_chunks", "INTEGER NOT NULL DEFAULT 0"),
    ("indexing_fingerprint", "TEXT"),
]

_MESSAGE_MIGRATIONS: list[tuple[str, str]] = [
    ("session_id", "TEXT NOT NULL DEFAULT 'default'"),
    ("commit_sha", "TEXT"),
    ("grounded", "INTEGER"),
    ("model", "TEXT"),
]

_CITATION_MIGRATIONS: list[tuple[str, str]] = [
    ("distance", "REAL"),
]


def _get_existing_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row["name"] for row in rows}


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Safely add backward-compatible columns/indexes to older SQLite databases."""
    repo_cols = _get_existing_columns(conn, "repositories")
    for col_name, col_def in _REPO_MIGRATIONS:
        if col_name not in repo_cols:
            conn.execute(f"ALTER TABLE repositories ADD COLUMN {col_name} {col_def}")

    msg_cols = _get_existing_columns(conn, "messages")
    for col_name, col_def in _MESSAGE_MIGRATIONS:
        if col_name not in msg_cols:
            conn.execute(f"ALTER TABLE messages ADD COLUMN {col_name} {col_def}")

    cit_cols = _get_existing_columns(conn, "citations")
    for col_name, col_def in _CITATION_MIGRATIONS:
        if col_name not in cit_cols:
            conn.execute(f"ALTER TABLE citations ADD COLUMN {col_name} {col_def}")

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_repo_session "
        "ON messages (repo_id, session_id, created_at)"
    )


def get_connection(db_path: str) -> sqlite3.Connection:
    """Open a sqlite3 connection with foreign keys and dict-like rows enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str) -> None:
    """Create the 3 SQLite tables and apply backward-compatible column migrations."""
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        _apply_migrations(conn)
        conn.commit()
    finally:
        conn.close()


def check_db(db_path: str) -> bool:
    """Verify SQLite accepts a basic query."""
    conn = get_connection(db_path)
    try:
        conn.execute("SELECT 1;").fetchone()
        return True
    finally:
        conn.close()


def recover_interrupted_jobs(db_path: str) -> list[str]:
    """Mark ingestion jobs interrupted by a server restart as failed."""
    placeholders = ", ".join("?" for _ in IN_PROGRESS_STATUSES)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            f"SELECT id FROM repositories WHERE status IN ({placeholders})",
            IN_PROGRESS_STATUSES,
        ).fetchall()
        stuck_ids = [row["id"] for row in rows]
        if stuck_ids:
            conn.execute(
                f"""
                UPDATE repositories
                SET status = 'failed',
                    error_message = 'Ingestion interrupted by server restart. Please re-index.',
                    updated_at = datetime('now')
                WHERE status IN ({placeholders})
                """,
                IN_PROGRESS_STATUSES,
            )
            conn.commit()
            logger.warning("Recovered %d interrupted ingestion job(s).", len(stuck_ids))
        return stuck_ids
    finally:
        conn.close()
