import { StrictMode } from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { LandingPage } from "../pages/LandingPage";
import { RepositoriesPage } from "../pages/RepositoriesPage";
import { RepositoryWorkspacePage } from "../pages/RepositoryWorkspacePage";
import { ApiClientError } from "../services/apiClient";
import { repoPilotApi } from "../services/repopilotApi";
import type { Repository } from "../types";

const READY_REPO: Repository = {
  id: "repo_1",
  repo_url: "https://github.com/keleshev/schema",
  owner: "keleshev",
  name: "schema",
  default_branch: "master",
  commit_sha: "310a1239b62f500284ce3bd91b7dabf70467f23e",
  description: "Schema validation library",
  primary_language: "Python",
  status: "ready",
  file_count: 14,
  chunk_count: 217,
  total_chunks: 217,
  embedded_chunks: 217,
  skipped_file_count: 6,
  error_message: null,
  created_at: "2026-12-25 10:00:00",
  updated_at: "2026-12-25 10:01:00",
};

describe("Repository Ingestion & Listing", () => {
  it("validates invalid GitHub URLs and submits valid URL to workspace", async () => {
    const user = userEvent.setup();
    vi.spyOn(repoPilotApi, "listRepositories").mockResolvedValue({
      repositories: [],
      total: 0,
    });
    const ingestSpy = vi.spyOn(repoPilotApi, "ingestRepository").mockResolvedValue({
      id: "repo_1",
      owner: "keleshev",
      name: "schema",
      repo_url: "https://github.com/keleshev/schema",
      status: "pending",
      created_at: "2026-12-25 10:00:00",
      message: "Ingestion started.",
    });
    vi.spyOn(repoPilotApi, "getRepository").mockResolvedValue(READY_REPO);
    vi.spyOn(repoPilotApi, "listMessages").mockResolvedValue({
      repository_id: "repo_1",
      session_id: null,
      messages: [],
      total: 0,
      limit: 100,
      offset: 0,
    });

    render(
      <MemoryRouter initialEntries={["/"]}>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/repositories/:repoId" element={<RepositoryWorkspacePage />} />
        </Routes>
      </MemoryRouter>
    );

    const input = screen.getByLabelText("GitHub repository URL");
    await user.type(input, "http://evil.com/foo/bar");
    await user.click(screen.getByRole("button", { name: /analyze repository/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      /https:\/\/github\.com\/owner\/repository/i
    );
    expect(ingestSpy).not.toHaveBeenCalled();

    await user.clear(input);
    await user.type(input, "https://github.com/keleshev/schema");
    await user.click(screen.getByRole("button", { name: /analyze repository/i }));

    await waitFor(() => {
      expect(ingestSpy).toHaveBeenCalledWith({
        repo_url: "https://github.com/keleshev/schema",
        reindex: false,
      });
    });
    expect(
      await screen.findByRole("heading", { level: 2, name: "keleshev/schema" })
    ).toBeInTheDocument();
  });

  it("polls pending status until ready and stops on terminal state", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(repoPilotApi, "listRepositories").mockResolvedValue({
      repositories: [],
      total: 0,
    });
    vi.spyOn(repoPilotApi, "listMessages").mockResolvedValue({
      repository_id: "repo_1",
      session_id: null,
      messages: [],
      total: 0,
      limit: 100,
      offset: 0,
    });

    const getRepoSpy = vi
      .spyOn(repoPilotApi, "getRepository")
      .mockResolvedValueOnce({ ...READY_REPO, status: "fetching", commit_sha: null })
      .mockResolvedValueOnce(READY_REPO);

    render(
      <MemoryRouter initialEntries={["/repositories/repo_1"]}>
        <Routes>
          <Route path="/repositories/:repoId" element={<RepositoryWorkspacePage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText(/indexing repository/i)).toBeInTheDocument();
    await vi.advanceTimersByTimeAsync(2600);
    await waitFor(() => {
      expect(getRepoSpy).toHaveBeenCalledTimes(2);
    });
    expect(await screen.findByText("Ready")).toBeInTheDocument();
    vi.useRealTimers();
  });

  it("keeps polling past 5 minutes and displays live embedding progress", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(repoPilotApi, "listRepositories").mockResolvedValue({
      repositories: [],
      total: 0,
    });
    vi.spyOn(repoPilotApi, "listMessages").mockResolvedValue({
      repository_id: "repo_1",
      session_id: null,
      messages: [],
      total: 0,
      limit: 100,
      offset: 0,
    });

    let calls = 0;
    vi.spyOn(repoPilotApi, "getRepository").mockImplementation(async () => {
      calls += 1;
      if (calls < 125) {
        return {
          ...READY_REPO,
          status: "embedding",
          total_chunks: 200,
          embedded_chunks: Math.min(200, calls),
        };
      }
      return READY_REPO;
    });

    render(
      <MemoryRouter initialEntries={["/repositories/repo_1"]}>
        <Routes>
          <Route path="/repositories/:repoId" element={<RepositoryWorkspacePage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText("Embedding 1 / 200 chunks")).toBeInTheDocument();
    expect(screen.getByRole("progressbar", { name: /embedding progress/i })).toHaveAttribute(
      "aria-valuenow",
      "1"
    );

    for (let i = 0; i < 125; i += 1) {
      await vi.advanceTimersByTimeAsync(2500);
    }

    expect(await screen.findByText("Ready")).toBeInTheDocument();
    expect(calls).toBe(125);
    expect(
      screen.queryByText(/automatic status polling paused/i)
    ).not.toBeInTheDocument();
    vi.useRealTimers();
  });

  it("shows failed ingestion banner and polling error cleanly", async () => {
    vi.spyOn(repoPilotApi, "listRepositories").mockResolvedValue({
      repositories: [],
      total: 0,
    });
    vi.spyOn(repoPilotApi, "getRepository").mockResolvedValue({
      ...READY_REPO,
      status: "failed",
      error_message: "Public GitHub repository or ref was not found.",
    });

    render(
      <MemoryRouter initialEntries={["/repositories/repo_1"]}>
        <Routes>
          <Route path="/repositories/:repoId" element={<RepositoryWorkspacePage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText(/repository indexing failed/i)).toBeInTheDocument();
    expect(
      screen.getByText(/public github repository or ref was not found/i)
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /retry ingestion/i })).toBeInTheDocument();
  });

  it("handles polling API error cleanly", async () => {
    vi.spyOn(repoPilotApi, "listRepositories").mockResolvedValue({
      repositories: [],
      total: 0,
    });
    vi.spyOn(repoPilotApi, "getRepository").mockRejectedValue(
      new ApiClientError("Repository not found.", 404, "REPO_NOT_FOUND")
    );

    render(
      <MemoryRouter initialEntries={["/repositories/missing"]}>
        <Routes>
          <Route path="/repositories/:repoId" element={<RepositoryWorkspacePage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText(/unable to load repository/i)).toBeInTheDocument();
    expect(screen.getByText("Repository not found.")).toBeInTheDocument();
  });

  it("lists repositories, handles empty/error states, and requires delete confirmation", async () => {
    const user = userEvent.setup();

    // Sidebar and RepositoriesPage both fetch listRepositories on mount, so drive by phase.
    let phase: "error" | "list" | "empty" = "error";
    const listSpy = vi.spyOn(repoPilotApi, "listRepositories").mockImplementation(async () => {
      if (phase === "error") {
        throw new ApiClientError("Backend offline", 0, "NETWORK_ERROR");
      }
      if (phase === "list") {
        return { repositories: [READY_REPO], total: 1 };
      }
      return { repositories: [], total: 0 };
    });
    const deleteSpy = vi.spyOn(repoPilotApi, "deleteRepository").mockImplementation(async () => {
      phase = "empty";
    });

    render(
      <MemoryRouter initialEntries={["/repositories"]}>
        <Routes>
          <Route path="/repositories" element={<RepositoriesPage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText(/unable to load repositories/i)).toBeInTheDocument();
    phase = "list";
    await user.click(screen.getByRole("button", { name: /^retry$/i }));

    expect(
      await screen.findByRole("link", { name: "keleshev/schema" })
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /delete keleshev\/schema/i }));
    expect(screen.getByText(/permanently removes its sqlite metadata/i)).toBeInTheDocument();
    expect(deleteSpy).not.toHaveBeenCalled();

    const callsBeforeDelete = listSpy.mock.calls.length;
    await user.click(screen.getByRole("button", { name: /confirm delete/i }));
    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith("repo_1");
      expect(listSpy.mock.calls.length).toBeGreaterThan(callsBeforeDelete);
    });
    expect(
      await screen.findByRole("heading", { name: /no repositories indexed yet/i })
    ).toBeInTheDocument();
  });

  it("loads repository details cleanly under React StrictMode", async () => {
    vi.spyOn(repoPilotApi, "listRepositories").mockResolvedValue({
      repositories: [READY_REPO],
      total: 1,
    });
    vi.spyOn(repoPilotApi, "listMessages").mockResolvedValue({
      repository_id: "repo_1",
      session_id: null,
      messages: [],
      total: 0,
      limit: 100,
      offset: 0,
    });
    const getRepoSpy = vi
      .spyOn(repoPilotApi, "getRepository")
      .mockImplementation((_repoId, signal) => {
        return new Promise((resolve, reject) => {
          const timer = setTimeout(() => resolve(READY_REPO), 15);
          signal?.addEventListener("abort", () => {
            clearTimeout(timer);
            reject(new ApiClientError("Request was cancelled.", 0, "REQUEST_ABORTED"));
          });
        });
      });

    render(
      <StrictMode>
        <MemoryRouter initialEntries={["/repositories/repo_1"]}>
          <Routes>
            <Route path="/repositories/:repoId" element={<RepositoryWorkspacePage />} />
          </Routes>
        </MemoryRouter>
      </StrictMode>
    );

    expect(
      await screen.findByRole("heading", { level: 2, name: "keleshev/schema" })
    ).toBeInTheDocument();
    expect(getRepoSpy).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Ready")).toBeInTheDocument();
  });
});
