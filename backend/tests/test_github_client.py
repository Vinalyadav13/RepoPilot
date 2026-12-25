"""Unit tests for GitHub URL validation, redirect checks, and GitHubClient."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import pytest

from app.core.errors import (
    InvalidRedirectError,
    InvalidRepoUrlError,
    RepoNotFoundError,
    RepoTooLargeError,
    UpstreamRateLimitError,
)
from app.services.github_client import (
    GitHubClient,
    GitHubRepoRef,
    parse_github_url,
    validate_redirect_url,
)

SAMPLE_SHA = "a" * 40


def _make_sample_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("octocat-hello-aaa/README.md", "# Hello")
    return buf.getvalue()


class TestParseGitHubUrl:
    @pytest.mark.parametrize(
        ("raw", "owner", "name"),
        [
            ("https://github.com/tiangolo/fastapi", "tiangolo", "fastapi"),
            ("https://github.com/tiangolo/fastapi/", "tiangolo", "fastapi"),
            ("https://github.com/tiangolo/fastapi.git", "tiangolo", "fastapi"),
            ("  https://GITHUB.COM/octocat/Hello-World  ", "octocat", "Hello-World"),
            ("https://github.com/org-1/repo.name_2", "org-1", "repo.name_2"),
        ],
    )
    def test_valid_urls(self, raw: str, owner: str, name: str) -> None:
        ref = parse_github_url(raw)
        assert ref.owner == owner
        assert ref.name == name
        assert ref.canonical_url == f"https://github.com/{owner}/{name}"

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "http://github.com/owner/repo",
            "ftp://github.com/owner/repo",
            "file:///etc/passwd",
            "git@github.com:owner/repo.git",
            "https://evil.com/owner/repo",
            "https://github.com.evil.com/owner/repo",
            "https://www.github.com/owner/repo",
            "https://127.0.0.1/owner/repo",
            "https://localhost/owner/repo",
            "https://user:pass@github.com/owner/repo",
            "https://github.com:8443/owner/repo",
            "https://github.com/owner/repo?tab=readme",
            "https://github.com/owner/repo#readme",
            "https://github.com/owner",
            "https://github.com/owner/repo/tree/main",
            "https://github.com/owner/..",
            "https://github.com/-badowner/repo",
            "https://github.com/owner/repo with space",
        ],
    )
    def test_invalid_urls_rejected(self, raw: str) -> None:
        with pytest.raises(InvalidRepoUrlError):
            parse_github_url(raw)


class TestValidateRedirectUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "https://api.github.com/repos/o/r/zipball/abc",
            "https://codeload.github.com/o/r/legacy.zip/abc",
            "https://github.com/o/r/archive/abc.zip",
            "https://codeload.github.com:443/o/r/zip/abc",
        ],
    )
    def test_trusted_github_redirects_allowed(self, url: str) -> None:
        parsed = validate_redirect_url(url)
        assert parsed.scheme == "https"

    @pytest.mark.parametrize(
        "url",
        [
            "http://codeload.github.com/o/r/zip/abc",
            "https://evil.example.com/archive.zip",
            "https://codeload.github.com.evil.com/archive.zip",
            "https://127.0.0.1/archive.zip",
            "https://169.254.169.254/latest/meta-data/",
            "https://codeload.github.com:8443/archive.zip",
            "https://user:pass@codeload.github.com/archive.zip",
            "file:///etc/passwd",
        ],
    )
    def test_untrusted_redirects_blocked(self, url: str) -> None:
        with pytest.raises(InvalidRedirectError):
            validate_redirect_url(url)


class TestGitHubClient:
    def test_metadata_commit_and_pinned_zip_download(self, tmp_path: Path) -> None:
        zip_bytes = _make_sample_zip_bytes()
        seen_requests: list[tuple[str, str | None]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_requests.append((str(request.url), request.headers.get("Authorization")))
            if request.url.path == "/repos/octocat/hello":
                return httpx.Response(
                    200,
                    json={
                        "name": "hello",
                        "owner": {"login": "octocat"},
                        "private": False,
                        "default_branch": "main",
                        "description": "Demo repo",
                        "language": "Python",
                        "size": 12,
                        "stargazers_count": 5,
                    },
                )
            if request.url.path == "/repos/octocat/hello/commits/main":
                return httpx.Response(200, json={"sha": SAMPLE_SHA})
            if request.url.path == f"/repos/octocat/hello/zipball/{SAMPLE_SHA}":
                return httpx.Response(
                    302,
                    headers={"Location": f"https://codeload.github.com/octocat/hello/legacy.zip/{SAMPLE_SHA}"},
                )
            if request.url.host == "codeload.github.com":
                return httpx.Response(
                    200,
                    content=zip_bytes,
                    headers={"Content-Length": str(len(zip_bytes))},
                )
            return httpx.Response(404)

        client = GitHubClient(
            github_token="ghp_test_token_value",
            transport=httpx.MockTransport(handler),
        )
        ref = GitHubRepoRef(owner="octocat", name="hello")
        meta = client.fetch_repo_metadata(ref)
        sha = client.resolve_commit_sha(ref, meta.default_branch)
        dest = tmp_path / "repo.zip"
        size = client.download_zipball(ref, sha, dest)

        assert meta.default_branch == "main"
        assert sha == SAMPLE_SHA
        assert size == len(zip_bytes)
        assert dest.read_bytes() == zip_bytes
        # Verify 3 API calls + 1 CDN redirect download.
        assert len(seen_requests) == 4
        # Ensure token is sent only to api.github.com and stripped on codeload redirect.
        assert seen_requests[0][1] == "Bearer ghp_test_token_value"
        assert seen_requests[1][1] == "Bearer ghp_test_token_value"
        assert seen_requests[2][1] == "Bearer ghp_test_token_value"
        assert seen_requests[3][0].startswith("https://codeload.github.com/")
        assert seen_requests[3][1] is None

    def test_private_repo_rejected(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"private": True, "default_branch": "main"},
            )

        client = GitHubClient(transport=httpx.MockTransport(handler))
        with pytest.raises(RepoNotFoundError):
            client.fetch_repo_metadata(GitHubRepoRef("octocat", "secret"))

    def test_rate_limit_403_mapped_to_429(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, headers={"X-RateLimit-Remaining": "0"})

        client = GitHubClient(transport=httpx.MockTransport(handler))
        with pytest.raises(UpstreamRateLimitError):
            client.fetch_repo_metadata(GitHubRepoRef("octocat", "hello"))

    def test_malicious_redirect_blocked_before_following(self, tmp_path: Path) -> None:
        called_evil = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal called_evil
            if request.url.host == "evil.example.com":
                called_evil = True
                return httpx.Response(200, content=b"evil")
            return httpx.Response(
                302, headers={"Location": "https://evil.example.com/payload.zip"}
            )

        client = GitHubClient(transport=httpx.MockTransport(handler))
        dest = tmp_path / "repo.zip"
        with pytest.raises(InvalidRedirectError):
            client.download_zipball(GitHubRepoRef("octocat", "hello"), SAMPLE_SHA, dest)
        assert called_evil is False
        assert not dest.exists()
        assert not dest.with_suffix(".zip.part").exists()

    def test_oversized_zip_stream_aborted_and_cleaned(self, tmp_path: Path) -> None:
        payload = b"x" * 2048

        def handler(_request: httpx.Request) -> httpx.Response:
            # Omit Content-Length to test streaming cap enforcement.
            return httpx.Response(200, content=payload)

        client = GitHubClient(
            max_repo_size_bytes=1024,
            transport=httpx.MockTransport(handler),
        )
        dest = tmp_path / "repo.zip"
        with pytest.raises(RepoTooLargeError):
            client.download_zipball(GitHubRepoRef("octocat", "hello"), SAMPLE_SHA, dest)
        assert not dest.exists()
        assert not dest.with_suffix(".zip.part").exists()
