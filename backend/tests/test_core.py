"""Smoke tests for SQLite schema, startup recovery, and /api/health."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db.sqlite import get_connection, init_db, recover_interrupted_jobs
from app.main import create_app


def test_sqlite_creates_exact_three_tables(tmp_path: Path) -> None:
    db_file = str(tmp_path / "test.db")
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        table_names = {row["name"] for row in rows}
    finally:
        conn.close()
    assert table_names == {"repositories", "messages", "citations"}


def test_recover_interrupted_jobs_marks_only_in_progress(tmp_path: Path) -> None:
    db_file = str(tmp_path / "test.db")
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        conn.executemany(
            "INSERT INTO repositories (id, repo_url, owner, name, status) VALUES (?, ?, ?, ?, ?)",
            [
                ("r1", "https://github.com/a/1", "a", "1", "fetching"),
                ("r2", "https://github.com/a/2", "a", "2", "embedding"),
                ("r3", "https://github.com/a/3", "a", "3", "ready"),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    recovered = recover_interrupted_jobs(db_file)
    assert set(recovered) == {"r1", "r2"}

    conn = get_connection(db_file)
    try:
        statuses = {
            row["id"]: row["status"]
            for row in conn.execute("SELECT id, status FROM repositories").fetchall()
        }
    finally:
        conn.close()
    assert statuses == {"r1": "failed", "r2": "failed", "r3": "ready"}


def test_health_endpoint(tmp_path: Path, monkeypatch) -> None:
    db_file = str(tmp_path / "health.db")
    monkeypatch.setenv("SQLITE_DB_PATH", db_file)
    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "tmp"))
    get_settings.cache_clear()

    try:
        with TestClient(create_app()) as client:
            resp = client.get("/api/health")
    finally:
        get_settings.cache_clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
