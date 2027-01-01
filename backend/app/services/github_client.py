"""GitHub URL validation, metadata fetch, commit SHA pinning, and safe ZIP download."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

from app.core.errors import (
    InvalidRedirectError,
    InvalidRepoUrlError,
    RepoNotFoundError,
    RepoTooLargeError,
    UpstreamRateLimitError,
    UpstreamServiceError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)

GITHUB_API_BASE = "https://api.github.com"
ALLOWED_REPO_HOSTS = frozenset({"github.com"})
ALLOWED_DOWNLOAD_HOSTS = frozenset({"api.github.com", "codeload.github.com", "github.com"})
REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
MAX_REDIRECTS = 5
STREAM_CHUNK_SIZE = 65536

_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class GitHubRepoRef:
    """Validated public GitHub repository reference."""

    owner: str
    name: str

    @property
    def canonical_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}"


@dataclass(frozen=True)
class RepoMetadata:
    """Basic metadata returned by GitHub REST API."""

    owner: str
    name: str
    repo_url: str
    default_branch: str
    description: str | None
    primary_language: str | None
    size_kb: int
    stargazers_count: int


def parse_github_url(raw_url: str) -> GitHubRepoRef:
    """Validate and parse a public https://github.com/<owner>/<repo> URL.

    Strictly rejects non-HTTPS schemes, non-GitHub hosts, credentials,
    custom ports, query strings, fragments, and extra path segments
    to protect against SSRF and malformed input.
    """
    if not isinstance(raw_url, str):
        raise InvalidRepoUrlError("Repository URL must be a string.")

    cleaned = raw_url.strip()
    if not cleaned:
        raise InvalidRepoUrlError("Repository URL cannot be empty.")

    if any(ch.isspace() for ch in cleaned):
        raise InvalidRepoUrlError("Repository URL must not contain whitespace.")

    parsed = urlsplit(cleaned)

    if parsed.scheme.lower() != "https":
        raise InvalidRepoUrlError("Only https:// GitHub URLs are supported.")

    if parsed.username is not None or parsed.password is not None:
        raise InvalidRepoUrlError("Repository URL must not include credentials.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise InvalidRepoUrlError("Repository URL contains an invalid port.") from exc

    if port is not None:
        raise InvalidRepoUrlError("Custom ports are not allowed in repository URLs.")

    hostname = (parsed.hostname or "").lower()
    if hostname not in ALLOWED_REPO_HOSTS:
        raise InvalidRepoUrlError(
            "Only public https://github.com/<owner>/<repo> URLs are supported."
        )

    if parsed.query or parsed.fragment:
        raise InvalidRepoUrlError(
            "Repository URL must not include query parameters or fragments."
        )

    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) != 2:
        raise InvalidRepoUrlError(
            "URL must point directly to a repository: https://github.com/<owner>/<repo>."
        )

    owner, repo = path_parts
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _OWNER_RE.match(owner):
        raise InvalidRepoUrlError("Invalid GitHub repository owner name.")

    if repo in {"", ".", ".."} or not _REPO_RE.match(repo):
        raise InvalidRepoUrlError("Invalid GitHub repository name.")

    return GitHubRepoRef(owner=owner, name=repo)


def validate_redirect_url(url: str) -> httpx.URL:
    """Ensure a ZIP download redirect stays on trusted HTTPS GitHub hosts."""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise InvalidRedirectError("GitHub returned a malformed redirect URL.") from exc

    if parsed.scheme.lower() != "https":
        raise InvalidRedirectError(
            "Blocked redirect: ZIP download must stay on HTTPS."
        )

    if parsed.username or parsed.password:
        raise InvalidRedirectError(
            "Blocked redirect: credentials in redirect URL are not allowed."
        )

    if parsed.port is not None and parsed.port != 443:
        raise InvalidRedirectError(
            "Blocked redirect: non-standard port is not allowed."
        )

    host = (parsed.host or "").lower()
    if host not in ALLOWED_DOWNLOAD_HOSTS:
        raise InvalidRedirectError(
            f"Blocked redirect to untrusted host: {host or 'unknown'}."
        )

    return parsed


def _is_rate_limited(response: httpx.Response) -> bool:
    if response.status_code == 429:
        return True
    if response.status_code == 403:
        remaining = response.headers.get("X-RateLimit-Remaining")
        if remaining == "0":
            return True
    return False


def _raise_for_github_status(response: httpx.Response, *, context: str) -> None:
    if _is_rate_limited(response):
        raise UpstreamRateLimitError(
            "GitHub API rate limit reached. Try again later or configure GITHUB_TOKEN."
        )
    if response.status_code == 404:
        raise RepoNotFoundError("Public GitHub repository or ref was not found.")
    if response.status_code == 403:
        raise RepoNotFoundError(
            "Repository is not publicly accessible or access was forbidden by GitHub."
        )
    if response.status_code >= 400:
        raise UpstreamServiceError(
            f"GitHub API error while {context} (HTTP {response.status_code})."
        )


class GitHubClient:
    """Read-only HTTP client for public GitHub repositories."""

    def __init__(
        self,
        *,
        github_token: str | None = None,
        timeout_seconds: float = 30.0,
        max_repo_size_bytes: int = 25 * 1024 * 1024,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._github_token = github_token.strip() if github_token else None
        self._timeout = httpx.Timeout(timeout_seconds)
        self._max_repo_size_bytes = max_repo_size_bytes
        self._transport = transport

    def _build_headers(self, *, include_auth: bool = True) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "RepoPilot/0.1",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if include_auth and self._github_token:
            headers["Authorization"] = f"Bearer {self._github_token}"
        return headers

    def _new_client(self) -> httpx.Client:
        return httpx.Client(
            timeout=self._timeout,
            follow_redirects=False,
            transport=self._transport,
        )

    def _get_with_auth_fallback(
        self,
        client: httpx.Client,
        url: str,
        *,
        context: str,
    ) -> httpx.Response:
        """Send a GitHub GET request; retry once unauthenticated on 401."""
        include_auth = self._github_token is not None
        response = client.get(url, headers=self._build_headers(include_auth=include_auth))
        if response.status_code == 401 and include_auth:
            logger.warning(
                "GitHub API returned 401 while %s; retrying once without GITHUB_TOKEN.",
                context,
            )
            response = client.get(url, headers=self._build_headers(include_auth=False))
        return response

    def fetch_repo_metadata(self, ref: GitHubRepoRef) -> RepoMetadata:
        """API call 1/3: fetch repository metadata and default branch."""
        url = f"{GITHUB_API_BASE}/repos/{quote(ref.owner, safe='')}/{quote(ref.name, safe='')}"
        try:
            with self._new_client() as client:
                response = self._get_with_auth_fallback(
                    client, url, context="fetching repository metadata"
                )
        except httpx.TimeoutException as exc:
            raise UpstreamServiceError("Timed out contacting GitHub API.") from exc
        except httpx.RequestError as exc:
            raise UpstreamServiceError("Network error contacting GitHub API.") from exc

        _raise_for_github_status(response, context="fetching repository metadata")
        data = response.json()

        if data.get("private") is True:
            raise RepoNotFoundError("Only public GitHub repositories are supported.")

        default_branch = data.get("default_branch")
        if not isinstance(default_branch, str) or not default_branch.strip():
            raise UpstreamServiceError("Repository metadata is missing default branch.")

        size_kb = int(data.get("size") or 0)
        return RepoMetadata(
            owner=data.get("owner", {}).get("login") or ref.owner,
            name=data.get("name") or ref.name,
            repo_url=ref.canonical_url,
            default_branch=default_branch,
            description=data.get("description"),
            primary_language=data.get("language"),
            size_kb=size_kb,
            stargazers_count=int(data.get("stargazers_count") or 0),
        )

    def resolve_commit_sha(self, ref: GitHubRepoRef, branch: str) -> str:
        """API call 2/3: resolve exact commit SHA for the default branch."""
        encoded_branch = quote(branch, safe="")
        url = (
            f"{GITHUB_API_BASE}/repos/{quote(ref.owner, safe='')}/"
            f"{quote(ref.name, safe='')}/commits/{encoded_branch}"
        )
        try:
            with self._new_client() as client:
                response = self._get_with_auth_fallback(
                    client, url, context="resolving commit SHA"
                )
        except httpx.TimeoutException as exc:
            raise UpstreamServiceError("Timed out resolving repository commit SHA.") from exc
        except httpx.RequestError as exc:
            raise UpstreamServiceError("Network error resolving repository commit SHA.") from exc

        _raise_for_github_status(response, context="resolving commit SHA")
        sha = response.json().get("sha", "")
        if not isinstance(sha, str) or not _SHA_RE.match(sha):
            raise UpstreamServiceError("GitHub returned an invalid commit SHA.")
        return sha

    def download_zipball(
        self,
        ref: GitHubRepoRef,
        commit_sha: str,
        dest_path: Path,
    ) -> int:
        """API call 3/3: download ZIP archive pinned to commit_sha.

        Manually follows redirects so every hop is validated against
        ALLOWED_DOWNLOAD_HOSTS and Authorization headers are never sent
        to non-API hosts.
        """
        if not _SHA_RE.match(commit_sha):
            raise InvalidRepoUrlError("Commit SHA must be a 40-character hex string.")

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest_path.with_suffix(dest_path.suffix + ".part")
        current_url = httpx.URL(
            f"{GITHUB_API_BASE}/repos/{quote(ref.owner, safe='')}/"
            f"{quote(ref.name, safe='')}/zipball/{commit_sha}"
        )

        try:
            with self._new_client() as client:
                retried_unauth = False
                for _hop in range(MAX_REDIRECTS + 1):
                    # Send token only to api.github.com, never to CDN redirects.
                    send_auth = (
                        self._github_token is not None
                        and not retried_unauth
                        and current_url.host.lower() == "api.github.com"
                    )
                    headers = self._build_headers(include_auth=send_auth)

                    for _attempt in range(2):
                        with client.stream("GET", current_url, headers=headers) as response:
                            if response.status_code == 401 and send_auth:
                                logger.warning(
                                    "GitHub API returned 401 while downloading ZIP archive; "
                                    "retrying once without GITHUB_TOKEN."
                                )
                                retried_unauth = True
                                send_auth = False
                                headers = self._build_headers(include_auth=False)
                                continue

                            if response.status_code in REDIRECT_STATUS_CODES:
                                location = response.headers.get("Location")
                                if not location:
                                    raise InvalidRedirectError(
                                        "GitHub redirect response is missing Location header."
                                    )
                                next_url = current_url.join(location)
                                current_url = validate_redirect_url(str(next_url))
                                break

                            _raise_for_github_status(response, context="downloading ZIP archive")

                            content_length = response.headers.get("Content-Length")
                            if content_length and content_length.isdigit():
                                if int(content_length) > self._max_repo_size_bytes:
                                    limit_mb = self._max_repo_size_bytes // (1024 * 1024)
                                    raise RepoTooLargeError(
                                        f"Repository archive exceeds the {limit_mb} MB limit."
                                    )

                            total_bytes = 0
                            with part_path.open("wb") as out_file:
                                for chunk in response.iter_bytes(chunk_size=STREAM_CHUNK_SIZE):
                                    total_bytes += len(chunk)
                                    if total_bytes > self._max_repo_size_bytes:
                                        limit_mb = self._max_repo_size_bytes // (1024 * 1024)
                                        raise RepoTooLargeError(
                                            f"Repository archive exceeded the {limit_mb} MB limit."
                                        )
                                    out_file.write(chunk)

                            os.replace(part_path, dest_path)
                            logger.info(
                                "Downloaded %s/%s@%s (%d bytes).",
                                ref.owner,
                                ref.name,
                                commit_sha[:7],
                                total_bytes,
                            )
                            return total_bytes

                raise InvalidRedirectError("Too many redirects while downloading repository ZIP.")
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            part_path.unlink(missing_ok=True)
            raise UpstreamServiceError("Failed to download repository ZIP archive.") from exc
        except Exception:
            part_path.unlink(missing_ok=True)
            raise
