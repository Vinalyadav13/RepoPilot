"""Pydantic request and response schemas for RepoPilot API."""

from pydantic import BaseModel, Field, field_validator, model_validator


class IngestRepoRequest(BaseModel):
    """Request body for POST /api/repos/ingest."""

    repo_url: str = Field(..., min_length=1, max_length=300)
    reindex: bool = Field(default=False)


class RepoResponse(BaseModel):
    """Repository metadata and ingestion status."""

    id: str
    repo_url: str
    owner: str
    name: str
    default_branch: str | None = None
    commit_sha: str | None = None
    description: str | None = None
    primary_language: str | None = None
    status: str
    file_count: int = 0
    chunk_count: int = 0
    total_chunks: int = 0
    embedded_chunks: int = 0
    skipped_file_count: int = 0
    error_message: str | None = None
    created_at: str
    updated_at: str


class IngestRepoResponse(BaseModel):
    """Response body for POST /api/repos/ingest."""

    id: str
    owner: str
    name: str
    repo_url: str
    status: str
    created_at: str
    message: str


class RepoListResponse(BaseModel):
    """Response body for GET /api/repos."""

    repositories: list[RepoResponse]
    total: int


class AskQuestionRequest(BaseModel):
    """Request body for POST /api/repos/{repo_id}/ask."""

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=64)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("question")
    @classmethod
    def reject_empty_question(cls, value: str) -> str:
        if not value:
            raise ValueError("Question cannot be empty.")
        return value

    @field_validator("session_id", mode="before")
    @classmethod
    def normalize_session_id(cls, value: object) -> object:
        if value is None:
            return "default"
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or "default"
        return value

    @field_validator("session_id")
    @classmethod
    def validate_session_id_chars(cls, value: str) -> str:
        import re

        if not re.match(r"^[A-Za-z0-9_-]{1,64}$", value):
            raise ValueError("session_id must contain only letters, digits, '_' or '-'.")
        return value


class CitationResponse(BaseModel):
    """Backend-verified citation pointing to a pinned GitHub commit line range."""

    source_id: str = Field(..., pattern=r"^S\d+$")
    repository_id: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    start_line: int = Field(..., ge=1)
    end_line: int = Field(..., ge=1)
    language: str = Field(..., min_length=1)
    symbol_name: str | None = None
    distance: float | None = None
    similarity: float | None = None
    url: str = Field(..., min_length=1)
    snippet: str | None = None

    @model_validator(mode="after")
    def check_line_range(self) -> "CitationResponse":
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line.")
        return self


class AskQuestionResponse(BaseModel):
    """Response body for POST /api/repos/{repo_id}/ask."""

    repository_id: str
    question: str
    answer: str
    citations: list[CitationResponse]
    grounded: bool
    model: str | None = None
    session_id: str = "default"
    user_message_id: str | None = None
    assistant_message_id: str | None = None


class MessageResponse(BaseModel):
    """Single stored conversation message with associated verified citations."""

    id: str
    repository_id: str
    session_id: str
    role: str
    content: str
    commit_sha: str | None = None
    grounded: bool | None = None
    model: str | None = None
    created_at: str
    citations: list[CitationResponse] = Field(default_factory=list)


class MessageHistoryResponse(BaseModel):
    """Paginated chronological conversation history for one repository."""

    repository_id: str
    session_id: str | None = None
    messages: list[MessageResponse]
    total: int
    limit: int
    offset: int


class OverviewComponent(BaseModel):
    """Key directory, module, class, or function highlighted in a repo overview."""

    name: str = Field(..., min_length=1, max_length=200)
    type: str = Field(..., min_length=1, max_length=50)
    responsibility: str = Field(..., min_length=1, max_length=600)
    file_path: str | None = Field(default=None, max_length=300)


class OverviewRequest(BaseModel):
    """Optional request body for POST /api/repos/{repo_id}/overview."""

    force: bool = Field(default=False)


class RepoOverviewResponse(BaseModel):
    """Structured, commit-pinned repository overview."""

    repository_id: str
    commit_sha: str
    repository_name: str
    description: str | None = None
    purpose: str
    primary_languages: list[str] = Field(default_factory=list)
    important_directories: list[str] = Field(default_factory=list)
    key_components: list[OverviewComponent] = Field(default_factory=list)
    architecture: str
    implementation_details: list[str] = Field(default_factory=list)
    notable_dependencies: list[str] = Field(default_factory=list)
    context_sufficient: bool = True
    generated_at: str
    model: str | None = None
    cached: bool = False


class ErrorResponse(BaseModel):
    """Unified error response format."""

    error_code: str
    detail: str
