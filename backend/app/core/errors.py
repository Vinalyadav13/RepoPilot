"""Domain error types and unified FastAPI exception handlers."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

logger = get_logger(__name__)


class RepoPilotError(Exception):
    """Base application error mapped cleanly to an HTTP JSON response."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, detail: str, *, error_code: str | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        if error_code is not None:
            self.error_code = error_code


class InvalidRepoUrlError(RepoPilotError):
    status_code = 400
    error_code = "INVALID_REPO_URL"


class InvalidRedirectError(RepoPilotError):
    status_code = 502
    error_code = "INVALID_REDIRECT"


class RepoNotFoundError(RepoPilotError):
    status_code = 404
    error_code = "REPO_NOT_FOUND"


class RepoConflictError(RepoPilotError):
    status_code = 409
    error_code = "REPO_CONFLICT"


class RepoTooLargeError(RepoPilotError):
    status_code = 413
    error_code = "REPO_TOO_LARGE"


class UnsafeArchiveError(RepoPilotError):
    status_code = 422
    error_code = "UNSAFE_ARCHIVE"


class InvalidRepoContentError(RepoPilotError):
    status_code = 422
    error_code = "INVALID_REPO_CONTENT"


class UpstreamRateLimitError(RepoPilotError):
    status_code = 429
    error_code = "UPSTREAM_RATE_LIMIT"


class UpstreamServiceError(RepoPilotError):
    status_code = 502
    error_code = "UPSTREAM_SERVICE_ERROR"


class RepoNotReadyError(RepoPilotError):
    status_code = 409
    error_code = "REPO_NOT_READY"


class InvalidRepoIdError(RepoPilotError):
    status_code = 400
    error_code = "INVALID_REPO_ID"


class InvalidQuestionError(RepoPilotError):
    status_code = 422
    error_code = "VALIDATION_ERROR"


class GeminiConfigError(RepoPilotError):
    status_code = 503
    error_code = "GEMINI_NOT_CONFIGURED"


class GeminiAuthError(RepoPilotError):
    status_code = 502
    error_code = "GEMINI_AUTH_ERROR"


class GeminiModelError(RepoPilotError):
    status_code = 502
    error_code = "GEMINI_MODEL_UNAVAILABLE"


class GeminiRateLimitError(RepoPilotError):
    status_code = 429
    error_code = "GEMINI_RATE_LIMIT"


class GeminiQuotaError(RepoPilotError):
    status_code = 429
    error_code = "GEMINI_QUOTA_EXCEEDED"


class GeminiTimeoutError(RepoPilotError):
    status_code = 504
    error_code = "GEMINI_TIMEOUT"


class GeminiServiceError(RepoPilotError):
    status_code = 502
    error_code = "GEMINI_SERVICE_ERROR"


class MessageNotFoundError(RepoPilotError):
    status_code = 404
    error_code = "MESSAGE_NOT_FOUND"


class InvalidMessageIdError(RepoPilotError):
    status_code = 400
    error_code = "INVALID_MESSAGE_ID"


class InvalidSessionIdError(RepoPilotError):
    status_code = 400
    error_code = "INVALID_SESSION_ID"


class OverviewNotFoundError(RepoPilotError):
    status_code = 404
    error_code = "OVERVIEW_NOT_FOUND"


class DatabaseError(RepoPilotError):
    status_code = 500
    error_code = "DATABASE_ERROR"


def register_exception_handlers(app: FastAPI) -> None:
    """Attach unified JSON error handlers to the FastAPI app."""

    @app.exception_handler(RepoPilotError)
    async def handle_domain_error(_request: Request, exc: RepoPilotError) -> JSONResponse:
        logger.warning("Domain error [%s]: %s", exc.error_code, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": exc.error_code, "detail": exc.detail},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Keep error message concise without echoing arbitrary payload internals.
        fields = [
            ".".join(str(part) for part in err.get("loc", []))
            for err in exc.errors()
        ]
        detail = f"Invalid request fields: {', '.join(fields)}" if fields else "Invalid request."
        return JSONResponse(
            status_code=422,
            content={"error_code": "VALIDATION_ERROR", "detail": detail},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_ERROR",
                "detail": "An unexpected server error occurred.",
            },
        )
