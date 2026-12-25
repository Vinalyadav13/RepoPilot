import { ExternalLink, FileCode2, X } from "lucide-react";
import { useEffect } from "react";
import type { Citation } from "../../types";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";

export interface CitationDrawerProps {
  citation: Citation | null;
  onClose: () => void;
}

export function isValidGitHubCitationUrl(url: string | null | undefined): boolean {
  if (!url) return false;
  return url.startsWith("https://github.com/");
}

export function CitationDrawer({ citation, onClose }: CitationDrawerProps) {
  useEffect(() => {
    if (!citation) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [citation, onClose]);

  if (!citation) return null;

  const hasValidUrl = isValidGitHubCitationUrl(citation.url);

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-[1px]"
      role="dialog"
      aria-modal="true"
      aria-label={`Citation ${citation.source_id}`}
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl bg-sidebar border-l border-border h-full flex flex-col shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3 border-b border-border px-5 py-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <Badge variant="accent" mono>
              {citation.source_id}
            </Badge>
            <h3 className="text-sm font-semibold text-text font-mono truncate">
              {citation.file_path}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close citation details"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md text-text-secondary hover:text-text hover:bg-elevated cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {/* Verified metadata */}
          <div className="rounded-xl border border-border bg-card p-4 space-y-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="text-muted">File path</span>
              <span className="font-mono text-text break-all text-right">
                {citation.file_path}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-muted">Line range</span>
              <span className="font-mono text-text">
                L{citation.start_line}–L{citation.end_line}
              </span>
            </div>
            {citation.symbol_name && (
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted">Symbol</span>
                <span className="font-mono text-text break-all text-right">
                  {citation.symbol_name}
                </span>
              </div>
            )}
            <div className="flex items-center justify-between gap-2">
              <span className="text-muted">Language</span>
              <Badge variant="neutral" mono>
                {citation.language}
              </Badge>
            </div>
            {typeof citation.similarity === "number" && (
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted">Similarity</span>
                <span className="font-mono text-text">
                  {(citation.similarity * 100).toFixed(1)}%
                </span>
              </div>
            )}
          </div>

          {/* Code snippet (safe text rendering, never HTML injection) */}
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-xs font-medium text-text-secondary">
              <FileCode2 className="h-3.5 w-3.5 text-accent" />
              <span>Retrieved source snippet</span>
            </div>
            {citation.snippet ? (
              <pre className="rounded-xl border border-border bg-bg p-4 text-xs font-mono text-text overflow-x-auto whitespace-pre-wrap break-words leading-relaxed">
                <code>{citation.snippet}</code>
              </pre>
            ) : (
              <div className="rounded-xl border border-dashed border-border bg-card/50 p-4 text-xs text-muted">
                No snippet preview stored for this citation. Open the pinned commit on GitHub to inspect the exact lines.
              </div>
            )}
          </div>
        </div>

        <div className="border-t border-border p-4 flex items-center justify-between gap-3 bg-card">
          {hasValidUrl ? (
            <a
              href={citation.url}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 text-xs font-medium text-accent hover:text-accent-hover transition-colors truncate"
            >
              <ExternalLink className="h-3.5 w-3.5 shrink-0" />
              <span className="truncate">Open pinned lines on GitHub</span>
            </a>
          ) : (
            <span className="text-xs text-muted">
              GitHub link unavailable for this citation.
            </span>
          )}
          <Button variant="secondary" size="sm" onClick={onClose}>
            Close
          </Button>
        </div>
      </div>
    </div>
  );
}
