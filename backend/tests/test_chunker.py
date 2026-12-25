"""Unit tests for code chunking (Python AST, overlap, nested defs, fallbacks)."""

from __future__ import annotations

from pathlib import Path

from app.services.chunker import MAX_CHUNK_CHARS, chunk_file, chunk_source_text


def _assert_lines_match_source(source: str, chunk) -> None:
    lines = source.splitlines()
    assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
    expected = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
    assert chunk.content == expected


class TestPythonChunking:
    def test_empty_and_whitespace_return_empty(self) -> None:
        assert chunk_source_text("", repo_id="r1", file_path="a.py", language="python") == []
        assert chunk_source_text("   \n\n\t\n", repo_id="r1", file_path="a.py", language="python") == []

    def test_preserves_functions_decorators_and_exact_lines(self) -> None:
        source = (
            "import os\n"
            "\n"
            "@staticmethod\n"
            "def greet(name: str) -> str:\n"
            "    return f'hello {name}'\n"
            "\n"
            "async def fetch_data():\n"
            "    return os.getcwd()\n"
        )
        chunks = chunk_source_text(source, repo_id="r1", file_path="app.py", language="python")
        assert len(chunks) == 3

        assert chunks[0].symbol_type == "module"
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 1

        assert chunks[1].symbol_name == "greet"
        assert chunks[1].symbol_type == "function"
        assert chunks[1].start_line == 3  # decorator included
        assert chunks[1].end_line == 5

        assert chunks[2].symbol_name == "fetch_data"
        assert chunks[2].symbol_type == "async_function"
        assert chunks[2].start_line == 7
        assert chunks[2].end_line == 8

        for chunk in chunks:
            assert chunk.repo_id == "r1"
            assert chunk.file_path == "app.py"
            assert chunk.language == "python"
            _assert_lines_match_source(source, chunk)

    def test_nested_function_inside_compact_function(self) -> None:
        source = (
            "def outer(x):\n"
            "    def inner(y):\n"
            "        return y + 1\n"
            "    return inner(x) * 2\n"
        )
        chunks = chunk_source_text(source, repo_id="r1", file_path="nested.py", language="python")
        assert len(chunks) == 1
        assert chunks[0].symbol_name == "outer"
        assert "def inner(y):" in chunks[0].content
        _assert_lines_match_source(source, chunks[0])

    def test_large_class_split_into_header_methods_and_nested_class(self) -> None:
        lines = [
            "class Service:",
            "    '''Top-level service.'''",
            "    def alpha(self):",
        ]
        lines += [f"        a{i} = {i}" for i in range(12)]
        lines += ["    async def beta(self):"]
        lines += [f"        b{i} = {i}" for i in range(12)]
        lines += [
            "    class Config:",
            "        def load(self):",
            "            return True",
        ]
        source = "\n".join(lines) + "\n"

        chunks = chunk_source_text(
            source,
            repo_id="r1",
            file_path="service.py",
            language="python",
            max_lines=20,
            window_lines=15,
            overlap_lines=3,
        )
        names = [c.symbol_name for c in chunks]
        assert "Service" in names
        assert "Service.alpha" in names
        assert "Service.beta" in names
        assert "Service.Config" in names
        for chunk in chunks:
            _assert_lines_match_source(source, chunk)

    def test_overlapping_windows_for_oversized_function(self) -> None:
        body = [f"    v{i} = {i}" for i in range(45)]
        source = "def huge():\n" + "\n".join(body) + "\n    return v0\n"

        chunks = chunk_source_text(
            source,
            repo_id="r1",
            file_path="huge.py",
            language="python",
            max_lines=20,
            window_lines=20,
            overlap_lines=5,
        )
        assert len(chunks) >= 3
        # Verify real line overlap between consecutive windows.
        assert chunks[1].start_line <= chunks[0].end_line
        overlap_count = chunks[0].end_line - chunks[1].start_line + 1
        assert overlap_count == 5
        # Verify final line is covered.
        assert chunks[-1].end_line == len(source.splitlines())
        for chunk in chunks:
            _assert_lines_match_source(source, chunk)

    def test_syntax_error_falls_back_safely(self) -> None:
        broken = "def good():\n    return 1\n\ndef broken(\n    x = \n"
        chunks = chunk_source_text(broken, repo_id="r1", file_path="broken.py", language="python")
        assert len(chunks) >= 1
        assert any("def broken(" in c.content for c in chunks)
        for chunk in chunks:
            _assert_lines_match_source(broken, chunk)

    def test_embedding_text_includes_file_and_symbol(self) -> None:
        source = "def add(a, b):\n    return a + b\n"
        chunk = chunk_source_text(source, repo_id="r1", file_path="math_util.py", language="python")[0]
        assert chunk.embedding_text.startswith("File: math_util.py | Symbol: add (function)\n")
        assert "return a + b" in chunk.embedding_text


class TestFallbackAndEdgeCases:
    def test_javascript_regex_boundary_chunking(self) -> None:
        source = (
            "import { api } from './api';\n"
            "\n"
            "export function fetchUser(id) {\n"
            "  return api.get('/users/' + id);\n"
            "}\n"
            "\n"
            "export class UserStore {\n"
            "  constructor() {\n"
            "    this.items = [];\n"
            "  }\n"
            "}\n"
        )
        chunks = chunk_source_text(source, repo_id="r1", file_path="users.js", language="javascript")
        names = [c.symbol_name for c in chunks]
        assert "fetchUser" in names
        assert "UserStore" in names
        for chunk in chunks:
            _assert_lines_match_source(source, chunk)

    def test_markdown_heading_splitting(self) -> None:
        source = (
            "# Overview\n"
            "Intro line.\n"
            "\n"
            "## Setup\n"
            "Run pip install.\n"
        )
        chunks = chunk_source_text(source, repo_id="r1", file_path="README.md", language="markdown")
        assert len(chunks) == 2
        assert chunks[0].symbol_name == "Overview"
        assert chunks[1].symbol_name == "Setup"
        for chunk in chunks:
            _assert_lines_match_source(source, chunk)

    def test_single_giant_line_split_by_char_cap(self) -> None:
        giant = "a" * (MAX_CHUNK_CHARS * 2 + 123)
        chunks = chunk_source_text(giant, repo_id="r1", file_path="huge.txt", language="text")
        assert len(chunks) == 3
        assert all(c.start_line == 1 and c.end_line == 1 for c in chunks)
        assert "".join(c.content for c in chunks) == giant

    def test_chunk_file_reads_disk_and_skips_missing(self, tmp_path: Path) -> None:
        py_file = tmp_path / "demo.py"
        py_file.write_text("def ping():\n    return 'pong'\n", encoding="utf-8")
        chunks = chunk_file(py_file, repo_id="r1", relative_path="demo.py", language="python")
        assert len(chunks) == 1
        assert chunks[0].symbol_name == "ping"

        missing = chunk_file(
            tmp_path / "nope.py", repo_id="r1", relative_path="nope.py", language="python"
        )
        assert missing == []
