import type { BadgeVariant } from "../components/ui/Badge";
import type { RepoStatus } from "../types";

export const IN_PROGRESS_STATUSES: ReadonlySet<RepoStatus> = new Set([
  "pending",
  "fetching",
  "chunking",
  "embedding",
]);

export function isIngestionActive(status: RepoStatus): boolean {
  return IN_PROGRESS_STATUSES.has(status);
}

export function getRepoStatusMeta(status: RepoStatus): {
  label: string;
  variant: BadgeVariant;
  description: string;
} {
  switch (status) {
    case "pending":
      return {
        label: "Pending",
        variant: "neutral",
        description: "Queued for repository inspection.",
      };
    case "fetching":
      return {
        label: "Fetching",
        variant: "accent",
        description: "Resolving commit SHA and downloading source archive from GitHub.",
      };
    case "chunking":
      return {
        label: "Chunking",
        variant: "accent",
        description: "Filtering files and parsing functions, classes, and line ranges.",
      };
    case "embedding":
      return {
        label: "Embedding",
        variant: "accent",
        description: "Generating CPU embeddings and storing vectors in ChromaDB.",
      };
    case "ready":
      return {
        label: "Ready",
        variant: "success",
        description: "Indexed and ready for questions and overview generation.",
      };
    case "failed":
      return {
        label: "Failed",
        variant: "error",
        description: "Repository indexing failed. Review the error and retry.",
      };
  }
}

export function formatTimestamp(isoOrSqlite: string): string {
  if (!isoOrSqlite) return "";
  const normalized = isoOrSqlite.includes("T")
    ? isoOrSqlite
    : `${isoOrSqlite.replace(" ", "T")}Z`;
  const date = new Date(normalized);
  if (Number.isNaN(date.getTime())) return isoOrSqlite;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function shortSha(sha: string | null): string | null {
  if (!sha) return null;
  return sha.slice(0, 7);
}
