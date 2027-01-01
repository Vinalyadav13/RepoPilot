export type RepoStatus =
  | "pending"
  | "fetching"
  | "chunking"
  | "embedding"
  | "ready"
  | "failed";

export interface Repository {
  id: string;
  repo_url: string;
  owner: string;
  name: string;
  default_branch: string | null;
  commit_sha: string | null;
  description: string | null;
  primary_language: string | null;
  status: RepoStatus;
  file_count: number;
  chunk_count: number;
  total_chunks: number;
  embedded_chunks: number;
  skipped_file_count: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface IngestRepoRequest {
  repo_url: string;
  reindex?: boolean;
}

export interface IngestRepoResponse {
  id: string;
  owner: string;
  name: string;
  repo_url: string;
  status: RepoStatus;
  created_at: string;
  message: string;
}

export interface RepoListResponse {
  repositories: Repository[];
  total: number;
}

export interface Citation {
  source_id: string;
  repository_id: string;
  file_path: string;
  start_line: number;
  end_line: number;
  language: string;
  symbol_name: string | null;
  distance: number | null;
  similarity: number | null;
  url: string;
  snippet: string | null;
}

export interface AskQuestionRequest {
  question: string;
  session_id?: string;
}

export interface AskQuestionResponse {
  repository_id: string;
  question: string;
  answer: string;
  citations: Citation[];
  grounded: boolean;
  model: string | null;
  session_id: string;
  user_message_id: string | null;
  assistant_message_id: string | null;
}

export interface ConversationMessage {
  id: string;
  repository_id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  commit_sha: string | null;
  grounded: boolean | null;
  model: string | null;
  created_at: string;
  citations: Citation[];
}

export interface MessageHistoryResponse {
  repository_id: string;
  session_id: string | null;
  messages: ConversationMessage[];
  total: number;
  limit: number;
  offset: number;
}

export interface OverviewComponent {
  name: string;
  type: string;
  responsibility: string;
  file_path: string | null;
}

export interface RepoOverview {
  repository_id: string;
  commit_sha: string;
  repository_name: string;
  description: string | null;
  purpose: string;
  primary_languages: string[];
  important_directories: string[];
  key_components: OverviewComponent[];
  architecture: string;
  implementation_details: string[];
  notable_dependencies: string[];
  context_sufficient: boolean;
  generated_at: string;
  model: string | null;
  cached: boolean;
}

export interface HealthResponse {
  status: string;
  database: string;
  gemini_configured: string;
}

export interface ApiErrorPayload {
  error_code: string;
  detail: string;
}

export interface BreadcrumbItem {
  label: string;
  to?: string;
}
