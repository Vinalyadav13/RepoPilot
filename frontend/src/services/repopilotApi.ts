import { apiRequest } from "./apiClient";
import type {
  AskQuestionRequest,
  AskQuestionResponse,
  ConversationMessage,
  HealthResponse,
  IngestRepoRequest,
  IngestRepoResponse,
  MessageHistoryResponse,
  RepoListResponse,
  RepoOverview,
  Repository,
} from "../types";

export interface ListMessagesOptions {
  sessionId?: string;
  limit?: number;
  offset?: number;
}

/**
 * Centralized typed API service for all RepoPilot backend endpoints.
 * Components must not hardcode backend URLs or call fetch directly.
 */
export const repoPilotApi = {
  getHealth: () => apiRequest<HealthResponse>("/api/health"),

  listRepositories: () => apiRequest<RepoListResponse>("/api/repos"),

  getRepository: (repoId: string, signal?: AbortSignal) =>
    apiRequest<Repository>(`/api/repos/${encodeURIComponent(repoId)}`, { signal }),

  ingestRepository: (payload: IngestRepoRequest) =>
    apiRequest<IngestRepoResponse>("/api/repos/ingest", {
      method: "POST",
      body: payload,
      timeoutMs: 30_000,
    }),

  deleteRepository: (repoId: string) =>
    apiRequest<void>(`/api/repos/${encodeURIComponent(repoId)}`, {
      method: "DELETE",
    }),

  askQuestion: (repoId: string, payload: AskQuestionRequest) =>
    apiRequest<AskQuestionResponse>(`/api/repos/${encodeURIComponent(repoId)}/ask`, {
      method: "POST",
      body: payload,
      timeoutMs: 90_000,
    }),

  listMessages: (repoId: string, options: ListMessagesOptions = {}) => {
    const params = new URLSearchParams();
    if (options.sessionId) params.set("session_id", options.sessionId);
    if (options.limit !== undefined) params.set("limit", String(options.limit));
    if (options.offset !== undefined) params.set("offset", String(options.offset));
    const qs = params.toString();
    return apiRequest<MessageHistoryResponse>(
      `/api/repos/${encodeURIComponent(repoId)}/messages${qs ? `?${qs}` : ""}`
    );
  },

  getMessage: (repoId: string, messageId: string) =>
    apiRequest<ConversationMessage>(
      `/api/repos/${encodeURIComponent(repoId)}/messages/${encodeURIComponent(messageId)}`
    ),

  getOverview: (repoId: string) =>
    apiRequest<RepoOverview>(`/api/repos/${encodeURIComponent(repoId)}/overview`),

  generateOverview: (repoId: string, force = false) =>
    apiRequest<RepoOverview>(`/api/repos/${encodeURIComponent(repoId)}/overview`, {
      method: "POST",
      body: { force },
      timeoutMs: 90_000,
    }),
};
