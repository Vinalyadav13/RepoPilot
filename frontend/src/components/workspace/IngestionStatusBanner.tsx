import { AlertTriangle, CheckCircle2, Circle, Loader2, RefreshCw } from "lucide-react";
import type { RepoStatus, Repository } from "../../types";
import { getRepoStatusMeta, isIngestionActive } from "../../utils/repoStatus";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card } from "../ui/Card";

const STAGES: Array<{ key: RepoStatus; label: string }> = [
  { key: "pending", label: "Pending" },
  { key: "fetching", label: "Fetching" },
  { key: "chunking", label: "Chunking" },
  { key: "embedding", label: "Embedding" },
  { key: "ready", label: "Ready" },
];

export interface IngestionStatusBannerProps {
  repository: Repository;
  timedOutPolling: boolean;
  retrying: boolean;
  onRetry: () => void;
  onRefreshStatus: () => void;
}

export function IngestionStatusBanner({
  repository,
  timedOutPolling,
  retrying,
  onRetry,
  onRefreshStatus,
}: IngestionStatusBannerProps) {
  const statusMeta = getRepoStatusMeta(repository.status);
  const active = isIngestionActive(repository.status);
  const currentIdx = STAGES.findIndex((s) => s.key === repository.status);

  if (repository.status === "ready") {
    return null;
  }

  return (
    <Card padding="md" className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            {active ? (
              <Loader2 className="h-4 w-4 animate-spin text-accent shrink-0" />
            ) : (
              <AlertTriangle className="h-4 w-4 text-error shrink-0" />
            )}
            <span className="text-sm font-medium text-text">
              {active ? "Indexing repository..." : "Repository indexing failed"}
            </span>
            <Badge variant={statusMeta.variant}>{statusMeta.label}</Badge>
          </div>
          <p className="text-xs text-text-secondary">
            {repository.status === "failed" && repository.error_message
              ? repository.error_message
              : statusMeta.description}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {timedOutPolling && active && (
            <Button
              variant="secondary"
              size="sm"
              onClick={onRefreshStatus}
              leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
            >
              Check Status
            </Button>
          )}
          {repository.status === "failed" && (
            <Button
              variant="primary"
              size="sm"
              disabled={retrying}
              onClick={onRetry}
              leftIcon={<RefreshCw className={`h-3.5 w-3.5 ${retrying ? "animate-spin" : ""}`} />}
            >
              {retrying ? "Retrying..." : "Retry Ingestion"}
            </Button>
          )}
        </div>
      </div>

      {/* Honest stage stepper (no fake percentages) */}
      {repository.status !== "failed" && (
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          {STAGES.map((stage, idx) => {
            const isDone = currentIdx > idx;
            const isCurrent = currentIdx === idx;
            return (
              <div
                key={stage.key}
                className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 text-xs ${
                  isCurrent
                    ? "border-accent/50 bg-accent/10 text-text"
                    : isDone
                    ? "border-success/30 bg-success/10 text-success"
                    : "border-border bg-bg/50 text-muted"
                }`}
              >
                {isDone ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                ) : isCurrent ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0 text-accent" />
                ) : (
                  <Circle className="h-3.5 w-3.5 shrink-0" />
                )}
                <span className="truncate font-medium">{stage.label}</span>
              </div>
            );
          })}
        </div>
      )}

      {timedOutPolling && active && (
        <p className="text-xs text-warning">
          Automatic status polling paused after 5 minutes. Click &ldquo;Check Status&rdquo; to refresh manually.
        </p>
      )}
    </Card>
  );
}
