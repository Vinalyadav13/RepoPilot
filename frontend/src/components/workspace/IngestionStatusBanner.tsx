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
  retrying: boolean;
  onRetry: () => void;
}

export function IngestionStatusBanner({
  repository,
  retrying,
  onRetry,
}: IngestionStatusBannerProps) {
  const statusMeta = getRepoStatusMeta(repository.status);
  const active = isIngestionActive(repository.status);
  const currentIdx = STAGES.findIndex((s) => s.key === repository.status);
  const totalChunks = repository.total_chunks ?? 0;
  const embeddedChunks = Math.min(repository.embedded_chunks ?? 0, totalChunks);
  const hasEmbeddingProgress = repository.status === "embedding" && totalChunks > 0;
  const progressPercent = hasEmbeddingProgress
    ? Math.round((embeddedChunks / totalChunks) * 100)
    : 0;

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

      {/* Stage stepper */}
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

      {hasEmbeddingProgress && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs text-text-secondary font-mono">
            <span>
              Embedding {embeddedChunks} / {totalChunks} chunks
            </span>
            <span>{progressPercent}%</span>
          </div>
          <div
            role="progressbar"
            aria-label="Embedding progress"
            aria-valuenow={progressPercent}
            aria-valuemin={0}
            aria-valuemax={100}
            className="h-2 w-full overflow-hidden rounded-full bg-bg border border-border"
          >
            <div
              className="h-full bg-accent transition-all duration-300"
              style={{ width: `${progressPercent}%` }}
            />
          </div>
        </div>
      )}
    </Card>
  );
}
