import {
  ExternalLink,
  FolderTree,
  GitCommit,
  History,
  MessageSquare,
  RefreshCw,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useParams } from "react-router-dom";
import { AppLayout } from "../components/layout/AppLayout";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { ErrorState } from "../components/ui/ErrorState";
import { LoadingIndicator } from "../components/ui/LoadingIndicator";
import { ChatSection } from "../components/workspace/ChatSection";
import { CitationDrawer } from "../components/workspace/CitationDrawer";
import { ConversationHistorySection } from "../components/workspace/ConversationHistorySection";
import { IngestionStatusBanner } from "../components/workspace/IngestionStatusBanner";
import { OverviewSection } from "../components/workspace/OverviewSection";
import { useRepositoryStatus } from "../hooks/useRepositoryStatus";
import { repoPilotApi } from "../services/repopilotApi";
import type { Citation } from "../types";
import {
  getRepoStatusMeta,
  isIngestionActive,
  shortSha,
} from "../utils/repoStatus";

type WorkspaceTab = "overview" | "chat" | "history";

function parseTabParam(raw: string | null): WorkspaceTab {
  if (raw === "overview" || raw === "chat" || raw === "history") {
    return raw;
  }
  return "chat";
}

export function RepositoryWorkspacePage() {
  const { repoId } = useParams<{ repoId: string }>();
  const [searchParams, setSearchParams] = useSearchParams();
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(() =>
    parseTabParam(searchParams.get("tab"))
  );
  const [retrying, setRetrying] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);

  const {
    repository,
    loading,
    error,
    timedOutPolling,
    refresh,
  } = useRepositoryStatus(repoId);

  useEffect(() => {
    const paramTab = searchParams.get("tab");
    if (paramTab) {
      setActiveTab(parseTabParam(paramTab));
    }
  }, [searchParams]);

  const handleSelectTab = (tab: WorkspaceTab) => {
    setActiveTab(tab);
    setSearchParams({ tab }, { replace: true });
  };

  const handleReindex = async () => {
    if (!repository || retrying) return;
    setRetrying(true);
    setActionError(null);
    try {
      await repoPilotApi.ingestRepository({
        repo_url: repository.repo_url,
        reindex: true,
      });
      await refresh();
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Failed to restart repository indexing."
      );
    } finally {
      setRetrying(false);
    }
  };

  const displayName = repository
    ? `${repository.owner}/${repository.name}`
    : repoId ?? "Repository";

  return (
    <AppLayout
      title={displayName}
      breadcrumbs={[
        { label: "Repositories", to: "/repositories" },
        { label: displayName },
      ]}
    >
      {loading && !repository ? (
        <Card padding="lg" className="flex items-center justify-center py-14">
          <LoadingIndicator label="Loading repository workspace..." />
        </Card>
      ) : error && !repository ? (
        <ErrorState
          title="Unable to load repository"
          message={error}
          action={
            <div className="flex flex-wrap gap-2">
              <Button variant="secondary" size="sm" onClick={() => void refresh()}>
                Retry
              </Button>
              <Link to="/repositories">
                <Button variant="ghost" size="sm">
                  Back to Repositories
                </Button>
              </Link>
            </div>
          }
        />
      ) : repository ? (
        <div className="space-y-6">
          {/* Repository Header */}
          <Card padding="md" className="space-y-3">
            <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-3">
              <div className="min-w-0 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-lg sm:text-xl font-semibold text-text font-mono break-all">
                    {repository.owner}/{repository.name}
                  </h2>
                  <Badge variant={getRepoStatusMeta(repository.status).variant}>
                    {getRepoStatusMeta(repository.status).label}
                  </Badge>
                  {repository.primary_language && (
                    <Badge variant="neutral" mono>
                      {repository.primary_language}
                    </Badge>
                  )}
                </div>

                {repository.description && (
                  <p className="text-sm text-text-secondary">
                    {repository.description}
                  </p>
                )}

                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted font-mono">
                  {repository.commit_sha && (
                    <span className="inline-flex items-center gap-1" title={repository.commit_sha}>
                      <GitCommit className="h-3.5 w-3.5" />
                      {shortSha(repository.commit_sha)}
                    </span>
                  )}
                  {repository.status === "ready" && (
                    <span>
                      {repository.file_count} files · {repository.chunk_count} chunks
                    </span>
                  )}
                  <a
                    href={repository.repo_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-text-secondary hover:text-accent transition-colors"
                  >
                    <ExternalLink className="h-3 w-3" />
                    GitHub Repository
                  </a>
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={retrying || isIngestionActive(repository.status)}
                  onClick={() => void handleReindex()}
                  leftIcon={<RefreshCw className={`h-3.5 w-3.5 ${retrying ? "animate-spin" : ""}`} />}
                >
                  {retrying ? "Starting..." : "Re-index"}
                </Button>
              </div>
            </div>
          </Card>

          {actionError && (
            <ErrorState title="Action failed" message={actionError} />
          )}

          {/* Ingestion Status Banner (when pending/fetching/chunking/embedding/failed) */}
          <IngestionStatusBanner
            repository={repository}
            timedOutPolling={timedOutPolling}
            retrying={retrying}
            onRetry={() => void handleReindex()}
            onRefreshStatus={() => void refresh()}
          />

          {/* Workspace Tabs */}
          <div
            role="tablist"
            aria-label="Workspace sections"
            className="flex flex-wrap items-center gap-1.5 border-b border-border pb-2"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "chat"}
              onClick={() => handleSelectTab("chat")}
              className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors cursor-pointer ${
                activeTab === "chat"
                  ? "bg-elevated text-text border border-border"
                  : "text-text-secondary hover:text-text hover:bg-elevated/50 border border-transparent"
              }`}
            >
              <MessageSquare className="h-4 w-4 text-accent" />
              <span>AI Chat</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "overview"}
              onClick={() => handleSelectTab("overview")}
              className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors cursor-pointer ${
                activeTab === "overview"
                  ? "bg-elevated text-text border border-border"
                  : "text-text-secondary hover:text-text hover:bg-elevated/50 border border-transparent"
              }`}
            >
              <FolderTree className="h-4 w-4 text-accent" />
              <span>Overview</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "history"}
              onClick={() => handleSelectTab("history")}
              className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors cursor-pointer ${
                activeTab === "history"
                  ? "bg-elevated text-text border border-border"
                  : "text-text-secondary hover:text-text hover:bg-elevated/50 border border-transparent"
              }`}
            >
              <History className="h-4 w-4 text-accent" />
              <span>Conversation History</span>
            </button>
          </div>

          {/* Active Section */}
          <div>
            {activeTab === "chat" && (
              <ChatSection
                repoId={repository.id}
                isReady={repository.status === "ready"}
                onSelectCitation={setSelectedCitation}
              />
            )}
            {activeTab === "overview" && (
              <OverviewSection
                repoId={repository.id}
                isReady={repository.status === "ready"}
              />
            )}
            {activeTab === "history" && (
              <ConversationHistorySection
                repoId={repository.id}
                onSelectCitation={setSelectedCitation}
              />
            )}
          </div>
        </div>
      ) : null}

      <CitationDrawer
        citation={selectedCitation}
        onClose={() => setSelectedCitation(null)}
      />
    </AppLayout>
  );
}
