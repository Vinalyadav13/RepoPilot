"""Safe ZIP extraction and source file filtering for untrusted repositories."""

from __future__ import annotations

import stat
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from app.core.errors import RepoTooLargeError, UnsafeArchiveError
from app.core.logging import get_logger

logger = get_logger(__name__)

EXTRACT_CHUNK_SIZE = 65536
DEFAULT_MAX_MEMBER_COUNT = 10000
MAX_TREE_LINES = 300

IGNORED_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "out",
        "__pycache__",
        "venv",
        ".venv",
        ".env",
        "env",
        "target",
        "vendor",
        "coverage",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".idea",
        ".vscode",
        ".gradle",
        "bin",
        "obj",
    }
)

IGNORED_FILENAMES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "pipfile.lock",
        "go.sum",
    }
)

IGNORED_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".bundle.js",
    ".map",
)

SENSITIVE_EXTENSIONS = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".crt",
        ".cer",
        ".der",
        ".ppk",
        ".ovpn",
    }
)

SENSITIVE_EXACT_NAMES = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        ".pgpass",
        "kubeconfig",
        "credentials.json",
        "client_secret.json",
        "client_secrets.json",
    }
)

SENSITIVE_PREFIXES = (
    ".env.",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "terraform.tfstate",
)

SENSITIVE_DATA_EXTENSIONS = frozenset(
    {
        "",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".txt",
        ".xml",
        ".properties",
        ".env",
    }
)

SENSITIVE_KEYWORDS = (
    "credential",
    "secret",
    "serviceaccount",
    "service-account",
    "service_account",
)

EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".kt": "kotlin",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".scala": "scala",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".ps1": "powershell",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
    ".md": "markdown",
    ".mdx": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".xml": "xml",
    ".graphql": "graphql",
    ".gql": "graphql",
    ".proto": "protobuf",
}

SPECIAL_FILENAMES: dict[str, str] = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "procfile": "text",
    "readme": "markdown",
    "license": "text",
    "rakefile": "ruby",
    "gemfile": "ruby",
    "vagrantfile": "ruby",
}


@dataclass(frozen=True)
class FilteredFile:
    """Metadata for a safe, indexable repository file."""

    relative_path: str
    absolute_path: Path
    language: str
    size_bytes: int


@dataclass(frozen=True)
class FilterResult:
    """Output of filtering an extracted repository."""

    files: list[FilteredFile]
    skipped_count: int
    skipped_reasons: dict[str, int]
    file_tree_text: str


def _validate_member_path(member_name: str) -> PurePosixPath:
    """Validate a single ZIP entry path against zip-slip attacks."""
    if "\x00" in member_name:
        raise UnsafeArchiveError("Archive contains a path with null bytes.")

    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise UnsafeArchiveError("Archive contains an absolute path.")

    posix_path = PurePosixPath(normalized)
    if any(part == ".." for part in posix_path.parts):
        raise UnsafeArchiveError("Archive contains directory traversal ('..').")

    return posix_path


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return mode != 0 and stat.S_IFMT(mode) == stat.S_IFLNK


def _is_special_file(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    if mode == 0:
        return False
    file_type = stat.S_IFMT(mode)
    return file_type not in (0, stat.S_IFREG, stat.S_IFDIR, stat.S_IFLNK)


def safe_extract_zip(
    zip_path: Path,
    extract_dir: Path,
    *,
    max_uncompressed_bytes: int = 50 * 1024 * 1024,
    max_member_count: int = DEFAULT_MAX_MEMBER_COUNT,
) -> Path:
    """Safely extract a ZIP archive with zip-slip, symlink, and zip-bomb checks."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()
    total_extracted = 0

    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise UnsafeArchiveError("Downloaded file is not a valid ZIP archive.") from exc

    with zf:
        members = zf.infolist()
        if len(members) > max_member_count:
            raise RepoTooLargeError(
                f"Archive contains too many entries (limit: {max_member_count})."
            )

        for info in members:
            if _is_symlink(info):
                logger.warning("Skipping symlink entry in archive: %s", info.filename)
                continue
            if _is_special_file(info):
                raise UnsafeArchiveError("Archive contains forbidden special file.")

            posix_path = _validate_member_path(info.filename)
            if not posix_path.parts or posix_path.parts == (".",):
                continue

            target_path = (root_resolved / Path(*posix_path.parts)).resolve()
            if not target_path.is_relative_to(root_resolved):
                raise UnsafeArchiveError("Archive entry escapes extraction directory.")

            if info.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                while True:
                    chunk = src.read(EXTRACT_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_extracted += len(chunk)
                    if total_extracted > max_uncompressed_bytes:
                        limit_mb = max_uncompressed_bytes // (1024 * 1024)
                        raise RepoTooLargeError(
                            f"Uncompressed repository exceeds the {limit_mb} MB limit."
                        )
                    dst.write(chunk)

    logger.info("Safely extracted %d bytes into %s.", total_extracted, root_resolved.name)
    return root_resolved


def is_sensitive_path(relative_path: str) -> bool:
    """Return True if a path looks like a secret, key, or credential file."""
    posix = PurePosixPath(relative_path.replace("\\", "/"))
    filename = posix.name.lower()
    suffix = posix.suffix.lower()

    if filename in SENSITIVE_EXACT_NAMES:
        return True
    if any(filename.startswith(prefix) for prefix in SENSITIVE_PREFIXES):
        return True
    if suffix in SENSITIVE_EXTENSIONS:
        return True

    # Catch credential/secret config & data files without blocking code like secrets.py
    if suffix in SENSITIVE_DATA_EXTENSIONS:
        if any(keyword in filename for keyword in SENSITIVE_KEYWORDS):
            return True

    return False


def _detect_language(filename: str) -> str | None:
    lower = filename.lower()
    if lower in SPECIAL_FILENAMES:
        return SPECIAL_FILENAMES[lower]
    if lower.startswith("dockerfile."):
        return "dockerfile"
    ext = PurePosixPath(lower).suffix
    return EXTENSION_LANGUAGES.get(ext)


def _is_ignored_dir(relative_path: PurePosixPath) -> bool:
    return any(part.lower() in IGNORED_DIRS for part in relative_path.parts[:-1])


def _is_binary_or_non_utf8(file_path: Path) -> bool:
    try:
        with file_path.open("rb") as f:
            sample = f.read(8192)
        if b"\x00" in sample:
            return True
        # Validate full file is readable UTF-8 (file is already size-capped).
        file_path.read_bytes().decode("utf-8")
        return False
    except (OSError, UnicodeDecodeError):
        return True


def _resolve_repo_root(extract_dir: Path) -> Path:
    """Strip GitHub zipball's single top-level wrapper folder (<owner>-<repo>-<sha>)."""
    entries = list(extract_dir.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extract_dir


def _build_file_tree_text(paths: list[str]) -> str:
    sorted_paths = sorted(paths)
    if len(sorted_paths) <= MAX_TREE_LINES:
        return "\n".join(sorted_paths)
    remainder = len(sorted_paths) - MAX_TREE_LINES
    return "\n".join(sorted_paths[:MAX_TREE_LINES] + [f"... ({remainder} more files)"])


def filter_extracted_repo(
    extract_dir: Path,
    *,
    max_file_size_bytes: int = 200 * 1024,
    max_files_per_repo: int = 500,
) -> FilterResult:
    """Walk an extracted repo and return safe, UTF-8, indexable source files."""
    repo_root = _resolve_repo_root(extract_dir.resolve())
    accepted: list[FilteredFile] = []
    skipped_reasons: Counter[str] = Counter()

    all_files = sorted(p for p in repo_root.rglob("*") if p.is_file() and not p.is_symlink())

    for file_path in all_files:
        rel_posix = PurePosixPath(file_path.relative_to(repo_root).as_posix())
        rel_str = str(rel_posix)
        lower_name = rel_posix.name.lower()

        if _is_ignored_dir(rel_posix):
            skipped_reasons["ignored_dir"] += 1
            continue

        if is_sensitive_path(rel_str):
            skipped_reasons["sensitive_file"] += 1
            continue

        if lower_name in IGNORED_FILENAMES or lower_name.endswith(IGNORED_SUFFIXES):
            skipped_reasons["generated_or_lockfile"] += 1
            continue

        language = _detect_language(rel_posix.name)
        if language is None:
            skipped_reasons["unsupported_extension"] += 1
            continue

        size_bytes = file_path.stat().st_size
        if size_bytes == 0:
            skipped_reasons["empty_file"] += 1
            continue

        if size_bytes > max_file_size_bytes:
            skipped_reasons["file_too_large"] += 1
            continue

        if _is_binary_or_non_utf8(file_path):
            skipped_reasons["binary_or_non_utf8"] += 1
            continue

        if len(accepted) >= max_files_per_repo:
            skipped_reasons["max_files_limit"] += 1
            continue

        accepted.append(
            FilteredFile(
                relative_path=rel_str,
                absolute_path=file_path,
                language=language,
                size_bytes=size_bytes,
            )
        )

    skipped_count = sum(skipped_reasons.values())
    tree_text = _build_file_tree_text([f.relative_path for f in accepted])
    return FilterResult(
        files=accepted,
        skipped_count=skipped_count,
        skipped_reasons=dict(skipped_reasons),
        file_tree_text=tree_text,
    )
