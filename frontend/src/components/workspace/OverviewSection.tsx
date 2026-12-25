import {
  AlertTriangle,
  Cpu,
  FolderTree,
  Layers,
  Package,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ApiClientError } from "../../services/apiClient";
import { repoPilotApi } from "../../services/repopilotApi";
import type { RepoOverview } from "../../types";
import { formatTimestamp, shortSha } from "../../utils/repoStatus";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card } from "../ui/Card";
import { EmptyState } from "../ui/EmptyState";
import { ErrorState } from "../ui/ErrorState";
import { LoadingIndicator } from "../ui/LoadingIndicator";

export interface OverviewSectionProps {
  repoId: string;
  isReady: boolean;
}

export function OverviewSection({ repoId, isReady }: OverviewSectionProps) {
  const [overview, setOverview] = useState<RepoOverview | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [generating, setGenerating] = useState<boolean>(false);
  const [missingOverview, setMissingOverview] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadSavedOverview = useCallback(async () => {
    if (!isReady) return;
    setLoading(true);
    setError(null);
    setMissingOverview(false);

    try {
      const data = await repoPilotApi.getOverview(repoId);
      setOverview(data);
    } catch (err) {
      if (err instanceof ApiClientError && err.status === 404) {
        setOverview(null);
        setMissingOverview(true);
      } else {
        setError(err instanceof Error ? err.message : "Failed to load overview.");
      }
    } finally {
      setLoading(false);
    }
  }, [repoId, isReady]);

  useEffect(() => {
    setOverview(null);
    setMissingOverview(false);
    setError(null);
    if (isReady) {
      void loadSavedOverview();
    }
  }, [repoId, isReady, loadSavedOverview]);

  const handleGenerate = async (force: boolean) => {
    setGenerating(true);
    setError(null);
    try {
      const data = await repoPilotApi.generateOverview(repoId, force);
      setOverview(data);
      setMissingOverview(false);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to generate repository overview."
      );
    } finally {
      setGenerating(false);
    }
  };

  if (!isReady) {
    return (
      <EmptyState
        icon={<Layers className="h-5 w-5" />}
        title="Overview unavailable until indexing completes"
        description="Repository architecture overview requires indexed source chunks and a verified commit SHA."
      />
    );
  }

  if (loading) {
    return (
      <Card padding="lg" className="flex items-center justify-center py-12">
        <LoadingIndicator label="Checking saved repository overview..." />
      </Card>
    );
  }

  if (generating) {
    return (
      <Card padding="lg" className="flex flex-col items-center justify-center py-14 space-y-2">
        <LoadingIndicator label="Generating repository overview with Gemini..." />
        <p className="text-xs text-muted">
          Analyzing metadata, file tree, and representative code chunks.
        </p>
      </Card>
    );
  }

  if (error) {
    return (
      <ErrorState
        title="Overview error"
        message={error}
        action={
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" size="sm" onClick={() => void loadSavedOverview()}>
              Retry Load
            </Button>
            <Button variant="primary" size="sm" onClick={() => void handleGenerate(false)}>
              Generate Overview
            </Button>
          </div>
        }
      />
    );
  }

  if (missingOverview || !overview) {
    return (
      <EmptyState
        icon={<Sparkles className="h-5 w-5 text-accent" />}
        title="No repository overview generated yet"
        description="Generate a structured, commit-pinned summary covering purpose, key components, architecture, and dependencies."
        action={
          <Button
            onClick={() => void handleGenerate(false)}
            leftIcon={<Sparkles className="h-4 w-4" />}
          >
            Generate Overview
          </Button>
        }
      />
    );
  }

  return (
    <div className="space-y-5">
      {/* Metadata & Regenerate bar */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 text-xs text-text-secondary">
          <Badge variant={overview.cached ? "neutral" : "success"}>
            {overview.cached ? "Cached" : "Freshly Generated"}
          </Badge>
          {overview.model && (
            <Badge variant="neutral" mono>
              {overview.model}
            </Badge>
          )}
          <span className="font-mono text-muted">
            commit {shortSha(overview.commit_sha)}
          </span>
          <span className="text-muted">· {formatTimestamp(overview.generated_at)}</span>
        </div>

        <Button
          variant="secondary"
          size="sm"
          onClick={() => void handleGenerate(true)}
          leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
        >
          Regenerate
        </Button>
      </div>

      {!overview.context_sufficient && (
        <div className="flex items-start gap-2.5 rounded-xl border border-warning/30 bg-warning/10 p-3.5 text-xs text-text-secondary">
          <AlertTriangle className="h-4 w-4 text-warning shrink-0 mt-0.5" />
          <span>
            Limited repository context was available during generation; some implementation details may be incomplete.
          </span>
        </div>
      )}

      {/* Purpose & Architecture */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card padding="md" className="space-y-2.5">
          <h3 className="text-sm font-semibold text-text">Purpose</h3>
          <p className="text-sm text-text-secondary leading-relaxed whitespace-pre-line">
            {overview.purpose}
          </p>
          {overview.primary_languages.length > 0 && (
            <div className="pt-2 flex flex-wrap gap-1.5">
              {overview.primary_languages.map((lang) => (
                <Badge key={lang} variant="accent" mono>
                  {lang}
                </Badge>
              ))}
            </div>
          )}
        </Card>

        <Card padding="md" className="space-y-2.5">
          <h3 className="text-sm font-semibold text-text">High-Level Architecture</h3>
          <p className="text-sm text-text-secondary leading-relaxed whitespace-pre-line">
            {overview.architecture}
          </p>
        </Card>
      </div>

      {/* Key Components */}
      {overview.key_components.length > 0 && (
        <Card padding="md" className="space-y-3">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-accent" />
            <h3 className="text-sm font-semibold text-text">
              Key Components ({overview.key_components.length})
            </h3>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {overview.key_components.map((comp, idx) => (
              <div
                key={`${comp.name}-${idx}`}
                className="rounded-lg border border-border bg-bg/60 p-3.5 space-y-1.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-sm font-semibold font-mono text-text break-all">
                    {comp.name}
                  </span>
                  <Badge variant="neutral" mono>
                    {comp.type}
                  </Badge>
                </div>
                {comp.file_path && (
                  <p className="text-xs font-mono text-accent break-all">
                    {comp.file_path}
                  </p>
                )}
                <p className="text-xs text-text-secondary leading-relaxed">
                  {comp.responsibility}
                </p>
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* Directories, Implementation Details, Dependencies */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {overview.important_directories.length > 0 && (
          <Card padding="md" className="space-y-2.5">
            <div className="flex items-center gap-2 text-sm font-semibold text-text">
              <FolderTree className="h-4 w-4 text-accent" />
              <h3>Important Directories</h3>
            </div>
            <ul className="space-y-1.5 text-xs text-text-secondary font-mono">
              {overview.important_directories.map((dir) => (
                <li key={dir} className="break-words">
                  • {dir}
                </li>
              ))}
            </ul>
          </Card>
        )}

        {overview.implementation_details.length > 0 && (
          <Card padding="md" className="space-y-2.5">
            <h3 className="text-sm font-semibold text-text">Implementation Details</h3>
            <ul className="space-y-1.5 text-xs text-text-secondary leading-relaxed">
              {overview.implementation_details.map((item, idx) => (
                <li key={idx}>• {item}</li>
              ))}
            </ul>
          </Card>
        )}

        {overview.notable_dependencies.length > 0 && (
          <Card padding="md" className="space-y-2.5">
            <div className="flex items-center gap-2 text-sm font-semibold text-text">
              <Package className="h-4 w-4 text-accent" />
              <h3>Notable Dependencies</h3>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {overview.notable_dependencies.map((dep) => (
                <Badge key={dep} variant="neutral" mono>
                  {dep}
                </Badge>
              ))}
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
