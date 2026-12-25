"""Code chunking service using Python AST and safe fallback splitting."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger(__name__)

MAX_CHUNK_CHARS = 8000

_CODE_BOUNDARY_RE = re.compile(
    r"^\s*(?:"
    r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)|"
    r"(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)|"
    r"(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)|"
    r"(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*=|"
    r"(?:export\s+)?(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?\(|"
    r"func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)|"
    r"(?:pub(?:\([^)]+\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)|"
    r"(?:pub(?:\([^)]+\))?\s+)?struct\s+([A-Za-z_]\w*)|"
    r"(?:public|private|protected|internal)?\s*(?:static\s+)?(?:final\s+)?(?:class|interface|enum)\s+([A-Za-z_]\w*)|"
    r"def\s+([A-Za-z_]\w*)"
    r")"
)

_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

_CODE_FALLBACK_LANGUAGES = frozenset(
    {
        "javascript",
        "typescript",
        "java",
        "kotlin",
        "go",
        "rust",
        "c",
        "cpp",
        "csharp",
        "ruby",
        "php",
        "swift",
        "scala",
    }
)


@dataclass(frozen=True)
class CodeChunk:
    """A single indexed chunk of repository source code with exact 1-indexed lines."""

    chunk_id: str
    repo_id: str
    file_path: str
    language: str
    symbol_name: str | None
    symbol_type: str
    start_line: int
    end_line: int
    chunk_index: int
    content: str

    @property
    def embedding_text(self) -> str:
        """Header-enriched text used for semantic embedding."""
        header = f"File: {self.file_path}"
        if self.symbol_name:
            header += f" | Symbol: {self.symbol_name} ({self.symbol_type})"
        return f"{header}\n{self.content}"


@dataclass(frozen=True)
class _RawSpan:
    start_line: int
    end_line: int
    symbol_name: str | None
    symbol_type: str
    content: str


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    return "\n".join(lines[start_line - 1 : end_line])


def _node_start_line(node: ast.stmt) -> int:
    """Include decorators so routes/decorators stay attached to their function."""
    decorators = getattr(node, "decorator_list", None)
    if decorators:
        return min(d.lineno for d in decorators)
    return node.lineno


def _node_end_line(node: ast.stmt, fallback: int) -> int:
    return getattr(node, "end_lineno", None) or fallback


def _trim_blank_edges(lines: list[str], start_line: int, end_line: int) -> tuple[int, int] | None:
    s, e = start_line, end_line
    while s <= e and not lines[s - 1].strip():
        s += 1
    while e >= s and not lines[e - 1].strip():
        e -= 1
    if s > e:
        return None
    return s, e


def _split_char_oversized(span: _RawSpan, max_chars: int = MAX_CHUNK_CHARS) -> list[_RawSpan]:
    """Split a span whose character length exceeds max_chars (e.g. very long single line)."""
    if len(span.content) <= max_chars:
        return [span]

    # Prefer line-level grouping if multi-line content exists.
    span_lines = span.content.splitlines()
    if len(span_lines) > 1:
        parts: list[_RawSpan] = []
        buf: list[str] = []
        buf_chars = 0
        part_start = span.start_line
        for offset, line in enumerate(span_lines):
            line_no = span.start_line + offset
            added = len(line) + (1 if buf else 0)
            if buf and buf_chars + added > max_chars:
                parts.append(
                    _RawSpan(
                        start_line=part_start,
                        end_line=line_no - 1,
                        symbol_name=span.symbol_name,
                        symbol_type=span.symbol_type,
                        content="\n".join(buf),
                    )
                )
                buf = []
                buf_chars = 0
                part_start = line_no
            if len(line) > max_chars:
                for i in range(0, len(line), max_chars):
                    parts.append(
                        _RawSpan(
                            start_line=line_no,
                            end_line=line_no,
                            symbol_name=span.symbol_name,
                            symbol_type=span.symbol_type,
                            content=line[i : i + max_chars],
                        )
                    )
                part_start = line_no + 1
            else:
                buf.append(line)
                buf_chars += added
        if buf:
            parts.append(
                _RawSpan(
                    start_line=part_start,
                    end_line=span.end_line,
                    symbol_name=span.symbol_name,
                    symbol_type=span.symbol_type,
                    content="\n".join(buf),
                )
            )
        return parts

    # Single giant line.
    return [
        _RawSpan(
            start_line=span.start_line,
            end_line=span.end_line,
            symbol_name=span.symbol_name,
            symbol_type=span.symbol_type,
            content=span.content[i : i + max_chars],
        )
        for i in range(0, len(span.content), max_chars)
    ]


def _split_line_range(
    lines: list[str],
    start_line: int,
    end_line: int,
    *,
    symbol_name: str | None,
    symbol_type: str,
    max_lines: int,
    window_lines: int,
    overlap_lines: int,
) -> list[_RawSpan]:
    """Emit one span if small enough, or overlapping line windows if oversized."""
    trimmed = _trim_blank_edges(lines, start_line, end_line)
    if trimmed is None:
        return []
    s, e = trimmed
    length = e - s + 1
    if length <= max_lines:
        return _split_char_oversized(
            _RawSpan(s, e, symbol_name, symbol_type, _slice_lines(lines, s, e))
        )

    step = max(1, window_lines - overlap_lines)
    spans: list[_RawSpan] = []
    cursor = s
    while cursor <= e:
        win_end = min(cursor + window_lines - 1, e)
        sub_trim = _trim_blank_edges(lines, cursor, win_end)
        if sub_trim is not None:
            ss, se = sub_trim
            spans.extend(
                _split_char_oversized(
                    _RawSpan(ss, se, symbol_name, symbol_type, _slice_lines(lines, ss, se))
                )
            )
        if win_end == e:
            break
        cursor += step
    return spans


def _extract_python_class_spans(
    lines: list[str],
    node: ast.ClassDef,
    *,
    prefix: str | None,
    max_lines: int,
    window_lines: int,
    overlap_lines: int,
) -> list[_RawSpan]:
    """Keep compact classes whole; split large classes into header + methods."""
    start = _node_start_line(node)
    end = _node_end_line(node, start)
    qualified = f"{prefix}.{node.name}" if prefix else node.name

    if (end - start + 1) <= max_lines:
        return _split_line_range(
            lines,
            start,
            end,
            symbol_name=qualified,
            symbol_type="class",
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    spans: list[_RawSpan] = []
    member_nodes = [
        child
        for child in node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not member_nodes:
        return _split_line_range(
            lines,
            start,
            end,
            symbol_name=qualified,
            symbol_type="class",
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    first_member_start = _node_start_line(member_nodes[0])
    if first_member_start > start:
        spans.extend(
            _split_line_range(
                lines,
                start,
                first_member_start - 1,
                symbol_name=qualified,
                symbol_type="class",
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
        )

    cursor = first_member_start
    for member in member_nodes:
        m_start = _node_start_line(member)
        m_end = _node_end_line(member, m_start)

        # Preserve class-level attributes/comments sitting between methods.
        if m_start > cursor:
            spans.extend(
                _split_line_range(
                    lines,
                    cursor,
                    m_start - 1,
                    symbol_name=qualified,
                    symbol_type="class",
                    max_lines=max_lines,
                    window_lines=window_lines,
                    overlap_lines=overlap_lines,
                )
            )

        if isinstance(member, ast.ClassDef):
            spans.extend(
                _extract_python_class_spans(
                    lines,
                    member,
                    prefix=qualified,
                    max_lines=max_lines,
                    window_lines=window_lines,
                    overlap_lines=overlap_lines,
                )
            )
        else:
            sym_type = "async_method" if isinstance(member, ast.AsyncFunctionDef) else "method"
            spans.extend(
                _split_line_range(
                    lines,
                    m_start,
                    m_end,
                    symbol_name=f"{qualified}.{member.name}",
                    symbol_type=sym_type,
                    max_lines=max_lines,
                    window_lines=window_lines,
                    overlap_lines=overlap_lines,
                )
            )
        cursor = m_end + 1

    if cursor <= end:
        spans.extend(
            _split_line_range(
                lines,
                cursor,
                end,
                symbol_name=qualified,
                symbol_type="class",
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
        )
    return spans


def _chunk_python_ast(
    source: str,
    lines: list[str],
    *,
    max_lines: int,
    window_lines: int,
    overlap_lines: int,
) -> list[_RawSpan] | None:
    """Parse Python via ast.parse (read-only) and return semantic spans or None on syntax error."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None

    spans: list[_RawSpan] = []
    total_lines = len(lines)
    top_defs = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]

    if not top_defs:
        return _split_line_range(
            lines,
            1,
            total_lines,
            symbol_name=None,
            symbol_type="module",
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    cursor = 1
    for node in top_defs:
        start = _node_start_line(node)
        end = _node_end_line(node, start)

        if start > cursor:
            spans.extend(
                _split_line_range(
                    lines,
                    cursor,
                    start - 1,
                    symbol_name=None,
                    symbol_type="module",
                    max_lines=max_lines,
                    window_lines=window_lines,
                    overlap_lines=overlap_lines,
                )
            )

        if isinstance(node, ast.ClassDef):
            spans.extend(
                _extract_python_class_spans(
                    lines,
                    node,
                    prefix=None,
                    max_lines=max_lines,
                    window_lines=window_lines,
                    overlap_lines=overlap_lines,
                )
            )
        else:
            sym_type = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            spans.extend(
                _split_line_range(
                    lines,
                    start,
                    end,
                    symbol_name=node.name,
                    symbol_type=sym_type,
                    max_lines=max_lines,
                    window_lines=window_lines,
                    overlap_lines=overlap_lines,
                )
            )
        cursor = end + 1

    if cursor <= total_lines:
        spans.extend(
            _split_line_range(
                lines,
                cursor,
                total_lines,
                symbol_name=None,
                symbol_type="module",
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
        )

    spans.sort(key=lambda sp: (sp.start_line, sp.end_line))
    return spans


def _extract_boundary_symbol(line: str) -> str | None:
    match = _CODE_BOUNDARY_RE.match(line)
    if not match:
        return None
    for group in match.groups():
        if group:
            return group
    return None


def _chunk_by_regex_boundaries(
    lines: list[str],
    *,
    max_lines: int,
    window_lines: int,
    overlap_lines: int,
) -> list[_RawSpan]:
    """Split non-Python code near function/class/interface boundaries."""
    boundaries: list[tuple[int, str | None]] = []
    for idx, line in enumerate(lines, start=1):
        sym = _extract_boundary_symbol(line)
        if sym:
            boundaries.append((idx, sym))

    if not boundaries:
        return _split_line_range(
            lines,
            1,
            len(lines),
            symbol_name=None,
            symbol_type="block",
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    spans: list[_RawSpan] = []
    first_start = boundaries[0][0]
    if first_start > 1:
        spans.extend(
            _split_line_range(
                lines,
                1,
                first_start - 1,
                symbol_name=None,
                symbol_type="module",
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
        )

    for i, (b_start, b_sym) in enumerate(boundaries):
        b_end = boundaries[i + 1][0] - 1 if i + 1 < len(boundaries) else len(lines)
        spans.extend(
            _split_line_range(
                lines,
                b_start,
                b_end,
                symbol_name=b_sym,
                symbol_type="block",
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
        )
    return spans


def _chunk_markdown(
    lines: list[str],
    *,
    max_lines: int,
    window_lines: int,
    overlap_lines: int,
) -> list[_RawSpan]:
    """Split Markdown by heading lines with line-window fallback for long sections."""
    headings: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        match = _MARKDOWN_HEADING_RE.match(line)
        if match:
            headings.append((idx, match.group(2)))

    if not headings:
        return _split_line_range(
            lines,
            1,
            len(lines),
            symbol_name=None,
            symbol_type="section",
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    spans: list[_RawSpan] = []
    if headings[0][0] > 1:
        spans.extend(
            _split_line_range(
                lines,
                1,
                headings[0][0] - 1,
                symbol_name=None,
                symbol_type="section",
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
        )
    for i, (h_start, title) in enumerate(headings):
        h_end = headings[i + 1][0] - 1 if i + 1 < len(headings) else len(lines)
        spans.extend(
            _split_line_range(
                lines,
                h_start,
                h_end,
                symbol_name=title[:80],
                symbol_type="section",
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
        )
    return spans


def _make_chunk_id(repo_id: str, file_path: str, start_line: int, end_line: int, index: int) -> str:
    digest = hashlib.sha1(f"{repo_id}:{file_path}:{start_line}-{end_line}:{index}".encode("utf-8")).hexdigest()[:12]
    return f"{repo_id}_{index}_{digest}"


def chunk_source_text(
    source: str,
    *,
    repo_id: str,
    file_path: str,
    language: str,
    max_lines: int = 120,
    window_lines: int = 100,
    overlap_lines: int = 15,
) -> list[CodeChunk]:
    """Split source text into semantic chunks preserving 1-indexed line numbers."""
    if not source or not source.strip():
        return []

    lines = source.splitlines()
    if not lines:
        return []

    lang = language.lower()
    raw_spans: list[_RawSpan] | None = None

    if lang == "python":
        raw_spans = _chunk_python_ast(
            source,
            lines,
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )
        if raw_spans is None:
            logger.warning("AST parse failed for %s; using fallback chunker.", file_path)
            raw_spans = _chunk_by_regex_boundaries(
                lines,
                max_lines=max_lines,
                window_lines=window_lines,
                overlap_lines=overlap_lines,
            )
    elif lang in _CODE_FALLBACK_LANGUAGES:
        raw_spans = _chunk_by_regex_boundaries(
            lines,
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )
    elif lang == "markdown":
        raw_spans = _chunk_markdown(
            lines,
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )
    else:
        raw_spans = _split_line_range(
            lines,
            1,
            len(lines),
            symbol_name=None,
            symbol_type="block",
            max_lines=max_lines,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    chunks: list[CodeChunk] = []
    for idx, span in enumerate(raw_spans):
        if not span.content.strip():
            continue
        chunks.append(
            CodeChunk(
                chunk_id=_make_chunk_id(repo_id, file_path, span.start_line, span.end_line, idx),
                repo_id=repo_id,
                file_path=file_path,
                language=lang,
                symbol_name=span.symbol_name,
                symbol_type=span.symbol_type,
                start_line=span.start_line,
                end_line=span.end_line,
                chunk_index=idx,
                content=span.content,
            )
        )
    return chunks


def chunk_file(
    file_path: Path,
    *,
    repo_id: str,
    relative_path: str,
    language: str,
    max_lines: int = 120,
    window_lines: int = 100,
    overlap_lines: int = 15,
) -> list[CodeChunk]:
    """Read a UTF-8 file safely and return its CodeChunks."""
    try:
        source = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        logger.warning("Skipping unreadable file during chunking: %s", relative_path)
        return []

    return chunk_source_text(
        source,
        repo_id=repo_id,
        file_path=relative_path,
        language=language,
        max_lines=max_lines,
        window_lines=window_lines,
        overlap_lines=overlap_lines,
    )
