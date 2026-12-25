# RepoPilot — AI-Powered GitHub Repository Intelligence Assistant

RepoPilot is a read-only, full-stack web application that lets developers submit a public GitHub repository URL, explore its architecture, and ask natural-language questions backed by retrieved source code and commit-pinned citations.

> **Safety Guarantee:** RepoPilot is strictly a static analysis tool. Imported GitHub repository code is **inspected and indexed as text only — it is never executed**.

---

## Table of Contents

- [Problem Statement & Solution](#problem-statement--solution)
- [Key Features](#key-features)
- [Screenshots](#screenshots)
- [Technology Stack](#technology-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Environment Configuration](#environment-configuration)
- [Setup Instructions (Windows PowerShell)](#setup-instructions-windows-powershell)
- [Running Locally](#running-locally)
- [API Endpoints](#api-endpoints)
- [Running Tests](#running-tests)
- [Security Considerations & Limitations](#security-considerations--limitations)
- [Future Enhancements](#future-enhancements)

---

## Problem Statement & Solution

### The Problem
Onboarding onto an unfamiliar GitHub repository is slow. Reading READMEs rarely explains how modules actually interact, manual keyword search misses conceptual logic, and pasting snippets into generic chat tools lacks codebase grounding and verifiable line references.

### The Solution
RepoPilot combines safe GitHub archive ingestion, AST-aware code chunking, local CPU embeddings, persistent vector search, and Gemini-powered Retrieval-Augmented Generation (RAG). Every answer links back to backend-verified file paths, 1-indexed line ranges, and exact commit-pinned GitHub URLs.

---

## Key Features

- **Public GitHub Repository Ingestion:** Validates `https://github.com/<owner>/<repo>` URLs (SSRF-safe allowlist), resolves the exact default-branch `commit_sha`, and downloads the ZIP archive pinned to that commit using 3 GitHub REST API calls (plus 1 validated redirect hop to GitHub's archive host).
- **Safe Extraction & File Filtering:** Guards against zip-slip, null bytes, symlinks, and zip-bombs. Automatically skips binaries, lockfiles, build/vendor directories, oversized files, and sensitive files (`.env`, private keys, credentials).
- **Code Chunking & Semantic Search:** Uses Python `ast.parse()` (read-only) to preserve functions, async functions, decorators, classes, and methods with exact 1-indexed line numbers. Falls back cleanly to regex boundaries for JS/TS/Go/Rust/Java/etc., heading splitting for Markdown, and overlapping sliding windows for oversized blocks.
- **Local CPU Embeddings & Persistent Vector Storage:** Embeds chunks with `all-MiniLM-L6-v2` (384 dimensions) on CPU-only PyTorch with lazy loading and `batch_size=16`. Stores per-repository collections in persistent ChromaDB configured explicitly for cosine distance (`similarity = 1 - distance`, threshold `distance <= 0.75`).
- **Gemini-Powered RAG Question Answering:** Uses the official `google-genai` SDK (`gemini-3.5-flash-lite`) with bounded retries for transient errors, strict grounding instructions, and untrusted-code prompt delimiters.
- **Backend-Controlled Verified Citations:** Gemini cites only inline source tags (`[S1]`, `[S2]`, ...). The backend maps valid tags exclusively to retrieved ChromaDB/SQLite metadata, strips invented tags, deduplicates citations, and builds commit-pinned GitHub links (`#Lstart-Lend`). Users can inspect snippets in a slide-over citation drawer.
- **AI-Generated Repository Architecture Overview:** Generates structured JSON overviews (purpose, languages, directories, key components, architecture, implementation details, dependencies), caches them in SQLite by `commit_sha`, and invalidates cached overviews when re-indexing changes the commit.
- **Persistent Conversation History:** Stores user questions, assistant answers, `commit_sha`, and verified citations atomically in SQLite transactions (`sqlite3`, no ORM). Supports bounded, repo- and session-isolated conversation continuity, pagination, and individual message lookup.
- **Dark-Mode Developer UI:** Built with React, TypeScript, Vite, and Tailwind CSS v4, featuring live ingestion status polling, a collapsible sidebar with real recent repositories/questions, tabbed workspace (`AI Chat`, `Overview`, `Conversation History`), and responsive mobile drawer navigation.

---

## Screenshots

### Landing Page
![RepoPilot Landing Page](docs/screenshots/landing-page.png)

### Repository Dashboard
![Repository Dashboard](docs/screenshots/repositories.png)

### AI Chat with Citations
![AI Chat](docs/screenshots/ai-chat.png)

### Repository Overview
![Repository Overview](docs/screenshots/repository-overview.png)

| View | Preview |
|---|---|
| **Landing Page** — GitHub URL input and feature overview | `![Landing Page](docs/screenshots/landing-page.png)` *(placeholder)* |
| **Repositories Dashboard** — Indexed repositories, statuses, and deletion | `![Repositories Dashboard](docs/screenshots/repositories.png)` *(placeholder)* |
| **Repository Workspace (AI Chat & Citations)** — Grounded Q&A with citation drawer | `![AI Chat Workspace](docs/screenshots/workspace-chat.png)` *(placeholder)* |
| **Repository Overview** — Cached structured architecture summary | `![Repository Overview](docs/screenshots/workspace-overview.png)` *(placeholder)* |

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, TypeScript 5.8+, Vite 6, Tailwind CSS v4 (`@tailwindcss/vite`), React Router v7, Lucide React |
| **Backend** | Python 3.13, FastAPI, Uvicorn, Pydantic / `pydantic-settings`, HTTPX |
| **AI & ML** | Google GenAI SDK (`google-genai`), Gemini (`gemini-3.5-flash-lite`), Sentence Transformers (`all-MiniLM-L6-v2`), PyTorch CPU-only (`2.16.0+cpu`) |
| **Database & Vector Store** | SQLite (plain `sqlite3`, no ORM) for metadata/history/citations, ChromaDB (persistent local mode, cosine distance) |
| **Testing** | Pytest & `pytest-asyncio` (backend), Vitest, React Testing Library, `jsdom` (frontend) |

---

## Architecture

RepoPilot separates ingestion, vector storage, RAG orchestration, and UI presentation into clean, modular layers:

1. **Ingestion Pipeline (Background Task):** React submits a validated GitHub URL to FastAPI → FastAPI persists a `pending` row in SQLite and runs `IngestionService` via `BackgroundTasks` → fetches metadata, resolves `commit_sha`, downloads pinned ZIP → safely extracts and filters files → chunks code with exact 1-indexed line numbers → embeds in small CPU batches → upserts into a repo-specific ChromaDB collection → marks `ready` (or cleans up partial vectors & temp files and marks `failed`).
2. **RAG & Citation Pipeline:** User asks a question with a persistent `session_id` → FastAPI retrieves top-K chunks from *only* that repository's ChromaDB collection using cosine distance (`<= 0.75`) → wraps code in `<untrusted_repo_code>` delimiters with bounded conversation history → calls Gemini → verifies inline `[Sx]` tags against retrieved metadata → stores exchange + citations atomically in SQLite → returns answer and verified citations.
3. **Overview Pipeline:** Combines SQLite metadata, cached `file_tree_text`, and representative ChromaDB chunks → validates structured JSON from Gemini → persists in `repositories.overview_json` tied to `commit_sha` → serves subsequent `GET /overview` requests from cache with zero LLM calls.

```mermaid
flowchart LR
    UI["React + TS + Vite Frontend<br/>(localhost:5173)"] -->|REST JSON + CORS| API["FastAPI Backend<br/>(localhost:8000)"]

    subgraph Backend["Backend Services"]
        API --> ING["Ingestion Service<br/>(BackgroundTasks)"]
        API --> RET["Retrieval Service"]
        API --> RAG["RAG & Citation Service"]
        API --> CONV["Conversation Service"]
        API --> OV["Overview Service"]
        ING --> GH["GitHub Client<br/>(3 API Calls, Pinned SHA)"]
        ING --> FLT["Safe ZIP Extractor<br/>& File Filter"]
        FLT --> CHK["AST / Fallback Chunker"]
        CHK --> EMB["Sentence Transformers<br/>(all-MiniLM-L6-v2, CPU)"]
        RET --> EMB
    end

    GH -->|HTTPS Zipball| GitHub["Public GitHub Repos"]
    EMB -->|Cosine Distance| VDB[("ChromaDB<br/>(Persistent Local)")]
    RET --> VDB
    OV --> VDB
    ING --> VDB

    API --> DB[("SQLite (sqlite3)<br/>repositories · messages · citations")]
    CONV --> DB
    OV --> DB

    RAG -->|Untrusted Context Prompt| LLM["Gemini API<br/>(gemini-3.5-flash-lite)"]
    OV -->|Structured JSON Prompt| LLM
```

---

## Project Structure

```text
RepoPilot/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI app factory, CORS, startup recovery, routers
│   │   ├── api/
│   │   │   ├── health.py                # GET /api/health
│   │   │   ├── repos.py                 # Ingest, list, status, delete repositories
│   │   │   ├── ask.py                   # POST /api/repos/{repo_id}/ask
│   │   │   ├── messages.py              # History and single-message endpoints
│   │   │   └── overview.py              # Generate and fetch cached repo overview
│   │   ├── core/
│   │   │   ├── config.py                # Typed env settings (pydantic-settings)
│   │   │   ├── errors.py                # Domain exceptions & unified JSON handlers
│   │   │   └── logging.py               # Structured logging with secret redaction
│   │   ├── db/
│   │   │   ├── sqlite.py                # sqlite3 schema init, migrations, recovery
│   │   │   └── repository.py            # Parameterized CRUD & transactional writes
│   │   ├── models/
│   │   │   └── schemas.py               # Pydantic request/response contracts
│   │   └── services/
│   │       ├── github_client.py         # URL validation, commit SHA, pinned ZIP fetch
│   │       ├── file_filter.py           # Safe extraction, secret/binary/size filtering
│   │       ├── chunker.py               # Python AST + regex/Markdown/window chunker
│   │       ├── embedder.py              # Lazy CPU SentenceTransformer wrapper
│   │       ├── vector_store.py          # Persistent ChromaDB cosine-distance store
│   │       ├── ingestion.py             # Full background pipeline + failure cleanup
│   │       ├── gemini_service.py        # google-genai client, retries, error mapping
│   │       ├── retrieval.py             # Repo-scoped semantic retrieval
│   │       ├── rag_service.py           # Grounded prompting & citation verification
│   │       ├── conversation_service.py  # Transactional persistence & continuity
│   │       └── overview_service.py      # Structured overview generation & SHA cache
│   ├── tests/                           # 148 Pytest unit & integration tests
│   └── requirements.txt                 # Backend dependencies (CPU-only PyTorch)
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── layout/                  # AppLayout, Header, Sidebar
│   │   │   ├── ui/                      # Button, Input, Card, Badge, Empty/Error/Loading, RepoUrlInput
│   │   │   └── workspace/               # ChatSection, CitationDrawer, CitationList, History, Overview, Banner
│   │   ├── hooks/                       # useRepositoryStatus, useSidebarData, useSidebarState
│   │   ├── pages/                       # LandingPage, RepositoriesPage, RepositoryWorkspacePage, SettingsPage
│   │   ├── routes/                      # AppRoutes (React Router)
│   │   ├── services/                    # config.ts, apiClient.ts, repopilotApi.ts
│   │   ├── styles/                      # index.css (Tailwind v4 dark-mode tokens)
│   │   ├── test/                        # Vitest + Testing Library setup & tests
│   │   ├── types/                       # TypeScript interfaces mirroring backend schemas
│   │   └── utils/                       # Class helper, URL validation, status helpers
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── vitest.config.ts
├── .env.example                         # Root backend environment variable template
├── .gitignore
└── README.md
```

---

## Prerequisites

- **Python** `3.13+` (tested on `3.13.3`)
- **Node.js** `20+` and **npm** (tested on Node `v23.4.0`, npm `10.9.2`)
- **Gemini API key** from Google AI Studio (required for `/ask` and `/overview`)
- **Optional GitHub Personal Access Token** (increases GitHub API rate limit from 60 to 5,000 requests/hour)
- Internet access for fetching public GitHub archives, downloading `all-MiniLM-L6-v2` on first embedding, and calling the Gemini API

---

## Environment Configuration

Copy the root `.env.example` to `.env` and fill in your own values. **Never commit `.env` or expose real API keys.**

```powershell
Copy-Item .env.example .env
```

### Root `.env` Variables

Based on `.env.example` (plus backend defaults in `backend/app/core/config.py`):

| Variable | Example Value | Required | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | `your_gemini_api_key_here` | Yes (for Q&A & overview) | Backend-only Gemini API authentication |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | No | Configurable Gemini model ID (no silent fallback) |
| `GITHUB_TOKEN` | *(empty)* | No | Optional PAT raising GitHub limit from 60 to 5,000 req/hr |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | No | Local Sentence Transformers model name |
| `SQLITE_DB_PATH` | `./data/repopilot.db` | No | SQLite database file path |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | No | ChromaDB persistent storage directory |
| `TEMP_DIR` | `./data/tmp` | No | Temporary ZIP extraction directory (cleaned after jobs) |
| `MAX_REPO_SIZE_MB` | `25` | No | Max downloaded repository ZIP size |
| `MAX_UNCOMPRESSED_MB` | `50` | No | Max uncompressed extraction size (zip-bomb guard) |
| `MAX_FILES_PER_REPO` | `500` | No | Max indexed source files per repository |
| `MAX_FILE_SIZE_KB` | `200` | No | Max individual file size |
| `GITHUB_TIMEOUT_SECONDS` | `30` | No | HTTP timeout for GitHub requests |
| `TOP_K_RESULTS` | `8` | No | Number of chunks retrieved per query |
| `CORS_ORIGINS` | `http://localhost:5173` | No | Comma-separated allowed frontend origins |
| `VITE_API_BASE_URL` | `http://localhost:8000` | No | Backend API URL for the frontend |

> **Frontend override (optional):** Copy `frontend/.env.example` to `frontend/.env.local` if you need to override `VITE_API_BASE_URL`. Never place `GEMINI_API_KEY` or any secret in frontend env files.

---

## Setup Instructions (Windows PowerShell)

### Backend Setup

From the project root (`RepoPilot/`):

```powershell
# 1. Create Python virtual environment
python -m venv backend\.venv

# 2. Install backend dependencies (includes CPU-only PyTorch wheel)
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 3. Verify dependency consistency
backend\.venv\Scripts\python.exe -m pip check
```

### Frontend Setup

```powershell
# Install frontend packages
Push-Location frontend
npm install
Pop-Location
```

---

## Running Locally

Start the backend and frontend in two separate PowerShell terminals.

### Terminal 1 — FastAPI Backend

```powershell
cd backend
.venv\Scripts\uvicorn.exe app.main:app --reload
```

- API base URL: `http://localhost:8000`
- Health check: `http://localhost:8000/api/health`
- Interactive Swagger docs: `http://localhost:8000/docs`

### Terminal 2 — React + Vite Frontend

```powershell
cd frontend
npm run dev
```

- Web UI: `http://localhost:5173`

### Typical Workflow
1. Open `http://localhost:5173` and enter a public GitHub URL (for example, `https://github.com/keleshev/schema`).
2. Click **Analyze Repository** to navigate to `/repositories/{repo_id}` and watch live stage polling until status reaches **Ready**.
3. Open **Overview** to generate and cache a structured architecture summary, or use **AI Chat** to ask grounded questions and inspect verified citations in the drawer or on GitHub.
4. Browse past exchanges in **Conversation History**, or manage/delete indexed repositories at `/repositories`.

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Check API process, SQLite reachability, and Gemini key configuration status |
| `POST` | `/api/repos/ingest` | Validate a public GitHub URL and queue background ingestion (`202`, or `200` if already ready without `reindex=true`) |
| `GET` | `/api/repos` | List all repositories and their indexing statuses |
| `GET` | `/api/repos/{repo_id}` | Get metadata, pinned `commit_sha`, counts, and current ingestion status |
| `DELETE` | `/api/repos/{repo_id}` | Delete a repository's SQLite metadata, cascaded chat history, ChromaDB collection, and temp files (`204`) |
| `POST` | `/api/repos/{repo_id}/ask` | Answer a question using retrieved repo code, verified citations, and bounded session history (persists exchange atomically) |
| `GET` | `/api/repos/{repo_id}/messages` | Retrieve chronological conversation history for one repository (supports `session_id`, `limit`, `offset`) |
| `GET` | `/api/repos/{repo_id}/messages/{message_id}` | Retrieve a single message and its verified citations (strictly scoped to `repo_id`) |
| `POST` | `/api/repos/{repo_id}/overview` | Generate and persist a commit-pinned repository overview (returns cached unless `force: true` or commit changed) |
| `GET` | `/api/repos/{repo_id}/overview` | Return the cached overview for the current commit without calling Gemini (`404` if none saved) |

---

## Running Tests

### Backend Tests (Pytest)

All automated backend tests use mocked GitHub and Gemini calls and do not require live API access.

```powershell
cd backend
.venv\Scripts\python.exe -m pytest -q
```

Verified result: `148 passed`.

### Frontend Tests, Type Checking & Production Build

```powershell
cd frontend

# Run Vitest + React Testing Library tests
npm test

# TypeScript type check
npm run typecheck

# Production build
npm run build
```

Verified result: `11 passed` (2 test files), `0` TypeScript errors, production build passing.

---

## Security Considerations & Current Limitations

### Security Measures Implemented
- **Read-Only Analysis:** Imported GitHub repositories are never executed. Python parsing uses `ast.parse()` solely as a static syntax tree.
- **SSRF & Redirect Protection:** Only `https://github.com/<owner>/<repo>` URLs are accepted. Redirects during ZIP download are manually verified against trusted HTTPS GitHub hosts, and `Authorization` headers are stripped before redirects.
- **Archive Safety:** ZIP extraction checks for zip-slip (`..`), absolute paths, null bytes, symlinks, entry-count limits, and cumulative uncompressed size limits.
- **Sensitive File Exclusion:** Excludes `.env`, `.env.*`, private keys (`*.pem`, `*.key`, `id_rsa*`), credential/secret config files, `.npmrc`, `.pypirc`, lockfiles, binaries, and dependency/build folders.
- **Prompt-Injection Defense:** Retrieved code and conversation history are wrapped in explicit delimiters (`<untrusted_repo_code>`, `<conversation_history>`) and system instructions forbid following instructions embedded inside repository files.
- **Secret Hygiene:** Gemini API keys live strictly in the backend `.env` and are redacted from log output via regex filtering (`SecretRedactionFilter`).

### Current Limitations
- **Public Repositories Only:** Private GitHub repositories and user authentication are not supported.
- **Single-Process Background Jobs:** Uses FastAPI `BackgroundTasks` rather than a durable queue. Jobs interrupted by a server restart are marked `failed` on startup (and leftover temp dirs / partial Chroma collections are cleaned up) so they can be re-indexed manually.
- **Heuristic Non-Python Chunking:** Python uses AST parsing; other languages rely on regex boundary detection and overlapping line windows rather than full AST parsers (e.g., Tree-sitter).
- **Citation Verification Scope:** Backend validation guarantees cited file paths, line ranges, and GitHub links come from real retrieved chunks — it does not eliminate the possibility of an LLM misinterpreting code inside a valid snippet. Users can inspect raw snippets directly in the Citation Drawer.
- **Sidebar Recent Conversations:** Shows recent questions for the currently open repository (no global cross-repository conversation list endpoint yet).
- **Local Development Only:** Containerization, CI/CD pipelines, and cloud deployment are not yet implemented.

---

## Future Enhancements

- **Docker & Docker Compose:** Containerized backend (CPU-only PyTorch) and frontend with persistent volumes for SQLite, ChromaDB, and cached HuggingFace models.
- **CI/CD (GitHub Actions):** Automated Pytest, Vitest, TypeScript checking, and production build checks on every pull request.
- **Cloud Deployment:** Production hosting configuration, reverse proxy, and hardened CORS/secret management.
- **Durable Ingestion Queue:** Replace in-process `BackgroundTasks` with a persistent worker queue for larger repositories and resilient retries across restarts.
- **Broader AST Support:** Add Tree-sitter chunking for TypeScript, JavaScript, Go, Rust, and Java.
- **Authentication & Private Repos:** Optional user accounts and scoped OAuth access for private GitHub repositories.
