import {
  ArrowRight,
  FolderGit2,
  GitCommit,
  Plus,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AppLayout } from "../components/layout/AppLayout";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card } from "../components/ui/Card";
import { EmptyState } from "../components/ui/EmptyState";
import { ErrorState } from "../components/ui/ErrorState";
import { LoadingIndicator } from "../components/ui/LoadingIndicator";
import { repoPilotApi } from "../services/repopilotApi";
import type { Repository } from "../types";
import {
  formatTimestamp,
  getRepoStatusMeta,
  isIngestionActive,
  shortSha,
} from "../utils/repoStatus";

export function RepositoriesPage() {
  const navigate = useNavigate();
  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadRepositories = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await repoPilotApi.listRepositories();
      setRepositories(data.repositories);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load repositories.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRepositories();
  }, [loadRepositories]);

  const handleConfirmDelete = async (repoId: string) => {
    setDeletingId(repoId);
    setDeleteError(null);
    try {
      await repoPilotApi.deleteRepository(repoId);
      setConfirmDeleteId(null);
      window.dispatchEvent(new Event("repopilot:data-changed"));
      await loadRepositories();
    } catch (err) {
      setDeleteError(
        err instanceof Error ? err.message : "Failed to delete repository."
      );
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <AppLayout
      title="Repositories"
      breadcrumbs={[{ label: "RepoPilot", to: "/" }, { label: "Repositories" }]}
    >
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-text">Indexed Repositories</h2>
            <p className="text-sm text-text-secondary">
              Select a repository to inspect its architecture, ask questions, or review chat history.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <Button
              variant="secondary"
              size="md"
              onClick={() => void loadRepositories()}
              disabled={loading}
              leftIcon={<RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />}
            >
              Refresh
            </Button>
            <Link to="/">
              <Button leftIcon={<Plus className="h-4 w-4" />}>Analyze Repository</Button>
            </Link>
          </div>
        </div>

        {deleteError && (
          <ErrorState
            title="Deletion failed"
            message={deleteError}
            action={
              <Button variant="secondary" size="sm" onClick={() => setDeleteError(null)}>
                Dismiss
              </Button>
            }
          />
        )}

        {loading ? (
          <Card padding="lg" className="flex items-center justify-center py-12">
            <LoadingIndicator label="Loading repositories..." size="md" />
          </Card>
        ) : error ? (
          <ErrorState
            title="Unable to load repositories"
            message={error}
            action={
              <Button variant="secondary" size="sm" onClick={() => void loadRepositories()}>
                Retry
              </Button>
            }
          />
        ) : repositories.length === 0 ? (
          <EmptyState
            icon={<FolderGit2 className="h-5 w-5" />}
            title="No repositories indexed yet"
            description="Submit a public GitHub repository URL to index its codebase and start asking source-grounded questions."
            action={
              <Link to="/">
                <Button>Analyze a Repository</Button>
              </Link>
            }
          />
        ) : (
          <div className="space-y-3">
            {repositories.map((repo) => {
              const statusMeta = getRepoStatusMeta(repo.status);
              const isConfirming = confirmDeleteId === repo.id;
              const isDeleting = deletingId === repo.id;
              const sha = shortSha(repo.commit_sha);
              const active = isIngestionActive(repo.status);

              return (
                <Card key={repo.id} padding="md" className="space-y-3">
                  <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-3">
                    <div className="min-w-0 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <Link
                          to={`/repositories/${repo.id}`}
                          className="text-base font-semibold font-mono text-text hover:text-accent transition-colors break-all"
                        >
                          {repo.owner}/{repo.name}
                        </Link>
                        <Badge variant={statusMeta.variant}>{statusMeta.label}</Badge>
                        {repo.primary_language && (
                          <Badge variant="neutral" mono>
                            {repo.primary_language}
                          </Badge>
                        )}
                      </div>

                      {repo.description && (
                        <p className="text-sm text-text-secondary line-clamp-2">
                          {repo.description}
                        </p>
                      )}

                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted font-mono">
                        {sha && (
                          <span className="inline-flex items-center gap-1">
                            <GitCommit className="h-3.5 w-3.5" />
                            {sha}
                          </span>
                        )}
                        {repo.status === "ready" && (
                          <span>
                            {repo.file_count} files · {repo.chunk_count} chunks
                          </span>
                        )}
                        <span>Updated {formatTimestamp(repo.updated_at)}</span>
                      </div>

                      {repo.status === "failed" && repo.error_message && (
                        <p className="text-xs text-error">{repo.error_message}</p>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => navigate(`/repositories/${repo.id}`)}
                        rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
                      >
                        Open Workspace
                      </Button>

                      {!isConfirming && (
                        <Button
                          variant="ghost"
                          size="sm"
                          disabled={active || isDeleting}
                          title={
                            active
                              ? "Wait for indexing to finish before deleting"
                              : "Delete repository"
                          }
                          aria-label={`Delete ${repo.owner}/${repo.name}`}
                          onClick={() => {
                            setDeleteError(null);
                            setConfirmDeleteId(repo.id);
                          }}
                          leftIcon={<Trash2 className="h-3.5 w-3.5 text-error" />}
                        >
                          Delete
                        </Button>
                      )}
                    </div>
                  </div>

                  {isConfirming && (
                    <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 rounded-lg border border-error/30 bg-error/10 px-3.5 py-2.5">
                      <p className="text-xs text-text-secondary">
                        Delete <span className="font-mono text-text">{repo.owner}/{repo.name}</span>?
                        This permanently removes its SQLite metadata, indexed ChromaDB vectors, and all conversation history.
                      </p>
                      <div className="flex items-center gap-2 shrink-0">
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={isDeleting}
                          onClick={() => setConfirmDeleteId(null)}
                        >
                          Cancel
                        </Button>
                        <Button
                          variant="danger"
                          size="sm"
                          disabled={isDeleting}
                          onClick={() => void handleConfirmDelete(repo.id)}
                        >
                          {isDeleting ? "Deleting..." : "Confirm Delete"}
                        </Button>
                      </div>
                    </div>
                  )}
                </Card>
              );
            })}
          </div>
        )}
      </div>
    </AppLayout>
  );
}
