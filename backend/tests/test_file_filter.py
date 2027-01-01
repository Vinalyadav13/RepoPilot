"""Unit tests for safe ZIP extraction and repository file filtering."""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path

import pytest

from app.core.errors import RepoTooLargeError, UnsafeArchiveError
from app.services.file_filter import (
    _validate_member_path,
    filter_extracted_repo,
    is_sensitive_path,
    safe_extract_zip,
)


def _build_zip(zip_path: Path, entries: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return zip_path


class TestSafeExtractZip:
    def test_extracts_normal_archive(self, tmp_path: Path) -> None:
        zip_path = _build_zip(
            tmp_path / "ok.zip",
            {
                "owner-repo-sha/README.md": "# Repo",
                "owner-repo-sha/src/main.py": "print('hi')\n",
            },
        )
        out = safe_extract_zip(zip_path, tmp_path / "extracted")
        assert (out / "owner-repo-sha/src/main.py").exists()

    @pytest.mark.parametrize(
        "bad_name",
        [
            "../evil.txt",
            "folder/../../evil.txt",
            "/etc/passwd",
            "C:\\Windows\\System32\\evil.dll",
            "folder\\..\\..\\evil.txt",
        ],
    )
    def test_rejects_zip_slip_paths(self, tmp_path: Path, bad_name: str) -> None:
        zip_path = _build_zip(tmp_path / "slip.zip", {bad_name: "boom"})
        with pytest.raises(UnsafeArchiveError):
            safe_extract_zip(zip_path, tmp_path / "extracted")

    def test_rejects_null_byte_in_member_path(self) -> None:
        # zipfile.ZipInfo truncates at \x00 on write, so verify guard directly.
        with pytest.raises(UnsafeArchiveError):
            _validate_member_path("safe\x00evil.py")

    def test_skips_symlink_entry_and_extracts_safe_siblings(self, tmp_path: Path) -> None:
        zip_path = tmp_path / "sym.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            info = zipfile.ZipInfo("owner-repo-sha/link_to_etc")
            info.create_system = 3  # Unix
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
            zf.writestr("owner-repo-sha/src/main.py", "print('safe')\n")
        out = safe_extract_zip(zip_path, tmp_path / "extracted")
        assert not (out / "owner-repo-sha/link_to_etc").exists()
        assert not (out / "owner-repo-sha/link_to_etc").is_symlink()
        assert (out / "owner-repo-sha/src/main.py").read_text(encoding="utf-8") == "print('safe')\n"

    def test_rejects_fifo_special_file(self, tmp_path: Path) -> None:
        zip_path = tmp_path / "fifo.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            info = zipfile.ZipInfo("owner-repo-sha/named_pipe")
            info.create_system = 3  # Unix
            info.external_attr = (stat.S_IFIFO | 0o644) << 16
            zf.writestr(info, "")
        with pytest.raises(UnsafeArchiveError):
            safe_extract_zip(zip_path, tmp_path / "extracted")

    def test_rejects_uncompressed_size_limit(self, tmp_path: Path) -> None:
        zip_path = _build_zip(tmp_path / "bomb.zip", {"a.txt": "A" * 5000})
        with pytest.raises(RepoTooLargeError):
            safe_extract_zip(
                zip_path,
                tmp_path / "extracted",
                max_uncompressed_bytes=1024,
            )

    def test_rejects_corrupt_zip(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.zip"
        bad.write_bytes(b"not a zip file")
        with pytest.raises(UnsafeArchiveError):
            safe_extract_zip(bad, tmp_path / "extracted")


class TestSensitivePathDetection:
    @pytest.mark.parametrize(
        "path",
        [
            ".env",
            ".env.local",
            ".env.production",
            "backend/.env.example",
            "certs/server.key",
            "certs/fullchain.pem",
            "ssh/id_rsa",
            "ssh/id_ed25519.pub",
            ".npmrc",
            ".pypirc",
            "config/credentials.json",
            "config/secrets.yaml",
            "deploy/gcp-service-account.json",
            "infra/terraform.tfstate",
        ],
    )
    def test_sensitive_paths_blocked(self, path: str) -> None:
        assert is_sensitive_path(path) is True

    @pytest.mark.parametrize(
        "path",
        [
            "src/main.py",
            "src/auth/credentials.py",
            "src/utils/secrets_helper.ts",
            "README.md",
            "Dockerfile",
        ],
    )
    def test_normal_source_files_allowed(self, path: str) -> None:
        assert is_sensitive_path(path) is False


class TestFilterExtractedRepo:
    def test_filters_irrelevant_and_sensitive_files(self, tmp_path: Path) -> None:
        zip_path = _build_zip(
            tmp_path / "repo.zip",
            {
                "owner-repo-sha/README.md": "# Title\n",
                "owner-repo-sha/Dockerfile": "FROM python:3.13\n",
                "owner-repo-sha/src/app.py": "def run():\n    return 1\n",
                "owner-repo-sha/src/binary.py": b"abc\x00def",
                "owner-repo-sha/src/empty.py": "",
                "owner-repo-sha/src/big.py": "x = 1\n" * 200,
                "owner-repo-sha/.env": "API_KEY=secret",
                "owner-repo-sha/private.pem": "-----BEGIN KEY-----",
                "owner-repo-sha/config/secrets.yaml": "token: abc",
                "owner-repo-sha/node_modules/pkg/index.js": "module.exports = {}",
                "owner-repo-sha/static/bundle.min.js": "var a=1;",
                "owner-repo-sha/package-lock.json": "{}",
                "owner-repo-sha/logo.png": b"\x89PNG\r\n\x1a\n",
            },
        )
        extracted = safe_extract_zip(zip_path, tmp_path / "out")
        result = filter_extracted_repo(
            extracted,
            max_file_size_bytes=500,
            max_files_per_repo=10,
        )

        kept = {f.relative_path for f in result.files}
        assert kept == {"README.md", "Dockerfile", "src/app.py"}
        assert result.skipped_count == 10
        assert result.skipped_reasons["sensitive_file"] == 3
        assert result.skipped_reasons["ignored_dir"] == 1
        assert result.skipped_reasons["generated_or_lockfile"] == 2
        assert result.skipped_reasons["binary_or_non_utf8"] == 1
        assert result.skipped_reasons["empty_file"] == 1
        assert result.skipped_reasons["file_too_large"] == 1
        assert result.skipped_reasons["unsupported_extension"] == 1
        assert "src/app.py" in result.file_tree_text

    def test_enforces_max_files_limit(self, tmp_path: Path) -> None:
        entries = {f"o-r-s/file_{i}.py": f"x = {i}\n" for i in range(5)}
        zip_path = _build_zip(tmp_path / "many.zip", entries)
        extracted = safe_extract_zip(zip_path, tmp_path / "out")
        result = filter_extracted_repo(extracted, max_files_per_repo=3)

        assert len(result.files) == 3
        assert result.skipped_reasons["max_files_limit"] == 2
