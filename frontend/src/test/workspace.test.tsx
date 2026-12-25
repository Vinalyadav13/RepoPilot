import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ChatSection } from "../components/workspace/ChatSection";
import { CitationDrawer } from "../components/workspace/CitationDrawer";
import { ConversationHistorySection } from "../components/workspace/ConversationHistorySection";
import { OverviewSection } from "../components/workspace/OverviewSection";
import { ApiClientError } from "../services/apiClient";
import { repoPilotApi } from "../services/repopilotApi";
import type { Citation, RepoOverview } from "../types";

const OVERVIEW_DATA: RepoOverview = {
  repository_id: "repo_1",
  commit_sha: "310a1239b62f500284ce3bd91b7dabf70467f23e",
  repository_name: "keleshev/schema",
  description: "Schema validation",
  purpose: "Validates Python data structures.",
  primary_languages: ["Python"],
  important_directories: ["schema/"],
  key_components: [
    {
      name: "Schema",
      type: "class",
      responsibility: "Validates nested dicts and types.",
      file_path: "schema/__init__.py",
    },
  ],
  architecture: "Declarative Python validation library.",
  implementation_details: ["Recursive validate() calls."],
  notable_dependencies: [],
  context_sufficient: true,
  generated_at: "2026-12-25T12:00:00Z",
  model: "gemini-3.5-flash-lite",
  cached: true,
};

const SAMPLE_CITATION: Citation = {
  source_id: "S1",
  repository_id: "repo_1",
  file_path: "schema/__init__.py",
  start_line: 417,
  end_line: 426,
  language: "python",
  symbol_name: "Schema.is_valid",
  distance: 0.37,
  similarity: 0.63,
  url: "https://github.com/keleshev/schema/blob/310a1239b62f500284ce3bd91b7dabf70467f23e/schema/__init__.py#L417-L426",
  snippet: "def is_valid(self, data):\n    return True",
};

describe("Overview Integration", () => {
  it("displays cached overview without calling POST generate", async () => {
    const getSpy = vi.spyOn(repoPilotApi, "getOverview").mockResolvedValue(OVERVIEW_DATA);
    const postSpy = vi.spyOn(repoPilotApi, "generateOverview");

    render(<OverviewSection repoId="repo_1" isReady />);
    expect(await screen.findByText("Validates Python data structures.")).toBeInTheDocument();
    expect(screen.getByText("Cached")).toBeInTheDocument();
    expect(screen.getByText("schema/__init__.py")).toBeInTheDocument();
    expect(getSpy).toHaveBeenCalledWith("repo_1");
    expect(postSpy).not.toHaveBeenCalled();
  });

  it("handles missing overview (404) and generates on click, plus error state", async () => {
    const user = userEvent.setup();
    vi.spyOn(repoPilotApi, "getOverview").mockRejectedValue(
      new ApiClientError("No overview saved", 404, "OVERVIEW_NOT_FOUND")
    );
    const genSpy = vi
      .spyOn(repoPilotApi, "generateOverview")
      .mockRejectedValueOnce(new ApiClientError("Gemini rate limit", 429, "GEMINI_RATE_LIMIT"))
      .mockResolvedValueOnce({ ...OVERVIEW_DATA, cached: false });

    render(<OverviewSection repoId="repo_1" isReady />);
    const genBtn = await screen.findByRole("button", { name: /generate overview/i });
    await user.click(genBtn);

    expect(await screen.findByText("Gemini rate limit")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /generate overview/i }));
    await waitFor(() => {
      expect(genSpy).toHaveBeenCalledTimes(2);
    });
    expect(await screen.findByText("Freshly Generated")).toBeInTheDocument();
  });
});

describe("Chat, Citations & Conversation History", () => {
  it("submits questions with persistent session_id, preserves input on failure, and renders verified citations", async () => {
    const user = userEvent.setup();
    vi.spyOn(repoPilotApi, "listMessages").mockResolvedValue({
      repository_id: "repo_1",
      session_id: null,
      messages: [],
      total: 0,
      limit: 100,
      offset: 0,
    });

    const askSpy = vi
      .spyOn(repoPilotApi, "askQuestion")
      .mockRejectedValueOnce(new ApiClientError("Timeout", 504, "GEMINI_TIMEOUT"))
      .mockResolvedValueOnce({
        repository_id: "repo_1",
        question: "How does validation work?",
        answer: "Validation uses `Schema.is_valid` [S1].",
        citations: [SAMPLE_CITATION],
        grounded: true,
        model: "gemini-3.5-flash-lite",
        session_id: "sess_test",
        user_message_id: "u1",
        assistant_message_id: "a1",
      })
      .mockResolvedValueOnce({
        repository_id: "repo_1",
        question: "What else?",
        answer: "No additional matches.",
        citations: [],
        grounded: false,
        model: "gemini-3.5-flash-lite",
        session_id: "sess_test",
        user_message_id: "u2",
        assistant_message_id: "a2",
      });

    const onSelectCitation = vi.fn();
    render(
      <ChatSection
        repoId="repo_1"
        isReady
        onSelectCitation={onSelectCitation}
      />
    );

    const textarea = await screen.findByLabelText(/ask a question/i);
    const sendBtn = screen.getByRole("button", { name: /^send$/i });
    expect(sendBtn).toBeDisabled();

    // Failure preserves user's question
    await user.type(textarea, "How does validation work?");
    await user.click(sendBtn);
    expect(await screen.findByText("Timeout")).toBeInTheDocument();
    expect(textarea).toHaveValue("How does validation work?");

    // Retry succeeds
    await user.click(screen.getByRole("button", { name: /retry question/i }));
    expect(
      await screen.findByText("Validation uses `Schema.is_valid` [S1].")
    ).toBeInTheDocument();
    expect(textarea).toHaveValue("");

    // Second question reuses identical session_id
    await user.type(textarea, "What else?");
    await user.click(screen.getByRole("button", { name: /^send$/i }));
    expect(await screen.findByText("No additional matches.")).toBeInTheDocument();

    const firstSessionId = askSpy.mock.calls[1][1].session_id;
    const secondSessionId = askSpy.mock.calls[2][1].session_id;
    expect(firstSessionId).toBeTruthy();
    expect(secondSessionId).toBe(firstSessionId);

    // Click citation chip triggers drawer callback
    await user.click(screen.getByRole("button", { name: /\[S1\]/i }));
    expect(onSelectCitation).toHaveBeenCalledWith(SAMPLE_CITATION);
  });

  it("renders citation drawer safely with missing optional fields and exact external GitHub URL", () => {
    const minimalCitation: Citation = {
      source_id: "S2",
      repository_id: "repo_1",
      file_path: "README.md",
      start_line: 1,
      end_line: 12,
      language: "markdown",
      symbol_name: null,
      distance: null,
      similarity: null,
      url: "https://github.com/keleshev/schema/blob/310a1239b62f500284ce3bd91b7dabf70467f23e/README.md#L1-L12",
      snippet: null,
    };

    render(<CitationDrawer citation={minimalCitation} onClose={vi.fn()} />);
    const link = screen.getByRole("link", { name: /open pinned lines on github/i });
    expect(link).toHaveAttribute("href", minimalCitation.url);
    expect(link).toHaveAttribute("target", "_blank");
    expect(screen.getByText(/no snippet preview stored/i)).toBeInTheDocument();
  });

  it("loads chronological conversation history scoped to repoId and handles empty/error states", async () => {
    const listSpy = vi
      .spyOn(repoPilotApi, "listMessages")
      .mockRejectedValueOnce(new ApiClientError("History error", 500, "DATABASE_ERROR"))
      .mockResolvedValueOnce({
        repository_id: "repo_1",
        session_id: null,
        messages: [],
        total: 0,
        limit: 30,
        offset: 0,
      })
      .mockResolvedValueOnce({
        repository_id: "repo_2",
        session_id: null,
        messages: [
          {
            id: "m1",
            repository_id: "repo_2",
            session_id: "s1",
            role: "user",
            content: "First question",
            commit_sha: "abc1234",
            grounded: null,
            model: null,
            created_at: "2026-12-25 12:00:00",
            citations: [],
          },
          {
            id: "m2",
            repository_id: "repo_2",
            session_id: "s1",
            role: "assistant",
            content: "Second answer [S1]",
            commit_sha: "abc1234",
            grounded: true,
            model: "gemini-3.5-flash-lite",
            created_at: "2026-12-25 12:00:05",
            citations: [SAMPLE_CITATION],
          },
        ],
        total: 2,
        limit: 30,
        offset: 0,
      });

    const user = userEvent.setup();
    const { rerender } = render(
      <ConversationHistorySection repoId="repo_1" onSelectCitation={vi.fn()} />
    );

    expect(await screen.findByText("History error")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /retry/i }));
    expect(await screen.findByText(/no conversation history yet/i)).toBeInTheDocument();

    // Switching repoId fetches strictly repo_2's messages
    rerender(<ConversationHistorySection repoId="repo_2" onSelectCitation={vi.fn()} />);
    expect(await screen.findByText("First question")).toBeInTheDocument();
    expect(screen.getByText("Second answer [S1]")).toBeInTheDocument();
    expect(listSpy).toHaveBeenLastCalledWith("repo_2", { limit: 30, offset: 0 });
  });
});
