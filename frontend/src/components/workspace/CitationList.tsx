import { ExternalLink, FileCode2 } from "lucide-react";
import type { Citation } from "../../types";
import { isValidGitHubCitationUrl } from "./CitationDrawer";

export interface CitationListProps {
  citations: Citation[];
  onSelectCitation: (citation: Citation) => void;
}

export function CitationList({ citations, onSelectCitation }: CitationListProps) {
  if (citations.length === 0) return null;

  return (
    <div className="mt-3 pt-3 border-t border-border/80 space-y-2">
      <p className="text-[11px] font-semibold uppercase tracking-wider text-muted">
        Verified Sources ({citations.length})
      </p>
      <div className="flex flex-wrap gap-2">
        {citations.map((cit) => {
          const validUrl = isValidGitHubCitationUrl(cit.url);
          return (
            <div
              key={`${cit.source_id}-${cit.file_path}-${cit.start_line}`}
              className="inline-flex items-center rounded-lg border border-border bg-bg/80 hover:border-border-strong transition-colors max-w-full"
            >
              <button
                type="button"
                onClick={() => onSelectCitation(cit)}
                className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs text-left min-w-0 cursor-pointer hover:text-text"
                title={`Inspect ${cit.file_path}:${cit.start_line}-${cit.end_line}`}
              >
                <span className="font-mono font-semibold text-accent shrink-0">
                  [{cit.source_id}]
                </span>
                <FileCode2 className="h-3 w-3 text-muted shrink-0" />
                <span className="font-mono text-text truncate">
                  {cit.file_path}:{cit.start_line}-{cit.end_line}
                </span>
                {cit.symbol_name && (
                  <span className="hidden sm:inline font-mono text-text-secondary truncate">
                    ({cit.symbol_name})
                  </span>
                )}
              </button>

              {validUrl && (
                <a
                  href={cit.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  aria-label={`Open ${cit.source_id} on GitHub`}
                  title="Open pinned lines on GitHub"
                  className="px-2 py-1.5 border-l border-border text-text-secondary hover:text-accent transition-colors shrink-0"
                >
                  <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
