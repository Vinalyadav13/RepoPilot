import { Eye, MessageSquare, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { repoPilotApi } from "../../services/repopilotApi";
import type { Citation, ConversationMessage } from "../../types";
import { formatTimestamp, shortSha } from "../../utils/repoStatus";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card } from "../ui/Card";
import { EmptyState } from "../ui/EmptyState";
import { ErrorState } from "../ui/ErrorState";
import { LoadingIndicator } from "../ui/LoadingIndicator";
import { CitationList } from "./CitationList";

export interface ConversationHistorySectionProps {
  repoId: string;
  onSelectCitation: (citation: Citation) => void;
}

const PAGE_SIZE = 30;

export function ConversationHistorySection({
  repoId,
  onSelectCitation,
}: ConversationHistorySectionProps) {
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [offset, setOffset] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [inspectedMessage, setInspectedMessage] = useState<ConversationMessage | null>(null);
  const [inspectLoading, setInspectLoading] = useState<boolean>(false);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await repoPilotApi.listMessages(repoId, {
        limit: PAGE_SIZE,
        offset,
      });
      setMessages(res.messages);
      setTotal(res.total);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load conversation history."
      );
    } finally {
      setLoading(false);
    }
  }, [repoId, offset]);

  useEffect(() => {
    setOffset(0);
    setInspectedMessage(null);
  }, [repoId]);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  const handleInspectMessage = async (messageId: string) => {
    setInspectLoading(true);
    try {
      const detail = await repoPilotApi.getMessage(repoId, messageId);
      setInspectedMessage(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect message.");
    } finally {
      setInspectLoading(false);
    }
  };

  if (loading) {
    return (
      <Card padding="lg" className="flex items-center justify-center py-12">
        <LoadingIndicator label="Loading conversation history..." />
      </Card>
    );
  }

  if (error) {
    return (
      <ErrorState
        title="Unable to load conversation history"
        message={error}
        action={
          <Button variant="secondary" size="sm" onClick={() => void loadHistory()}>
            Retry
          </Button>
        }
      />
    );
  }

  if (messages.length === 0) {
    return (
      <EmptyState
        icon={<MessageSquare className="h-5 w-5" />}
        title="No conversation history yet"
        description="Questions and cited answers for this repository will be stored here chronologically."
      />
    );
  }

  const hasPrev = offset > 0;
  const hasNext = offset + messages.length < total;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-text-secondary">
          Showing {offset + 1}–{offset + messages.length} of {total} stored messages
        </p>
        <Button
          variant="secondary"
          size="sm"
          onClick={() => void loadHistory()}
          leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
        >
          Refresh
        </Button>
      </div>

      {inspectedMessage && (
        <Card elevated padding="md" className="space-y-2 border-accent/40">
          <div className="flex items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Badge variant="accent" mono>
                Message {inspectedMessage.id}
              </Badge>
              <Badge variant="neutral" mono>
                session {inspectedMessage.session_id}
              </Badge>
              {inspectedMessage.commit_sha && (
                <span className="font-mono text-muted">
                  commit {shortSha(inspectedMessage.commit_sha)}
                </span>
              )}
            </div>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setInspectedMessage(null)}
            >
              Close
            </Button>
          </div>
          <p className="text-xs text-text-secondary whitespace-pre-wrap break-words">
            {inspectedMessage.content}
          </p>
        </Card>
      )}

      <div className="space-y-3">
        {messages.map((msg) => {
          const isUser = msg.role === "user";
          return (
            <Card key={msg.id} padding="md" className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <Badge variant={isUser ? "accent" : "neutral"}>
                    {isUser ? "Question" : "Answer"}
                  </Badge>
                  <Badge variant="neutral" mono>
                    {msg.session_id}
                  </Badge>
                  {msg.commit_sha && (
                    <span className="font-mono text-muted">
                      @{shortSha(msg.commit_sha)}
                    </span>
                  )}
                  {!isUser && typeof msg.grounded === "boolean" && (
                    <Badge variant={msg.grounded ? "success" : "warning"}>
                      {msg.grounded ? "Grounded" : "Limited Context"}
                    </Badge>
                  )}
                </div>

                <div className="flex items-center gap-2 text-xs text-muted">
                  <span>{formatTimestamp(msg.created_at)}</span>
                  <button
                    type="button"
                    disabled={inspectLoading}
                    onClick={() => void handleInspectMessage(msg.id)}
                    className="inline-flex items-center gap-1 text-text-secondary hover:text-text cursor-pointer"
                    title="Inspect individual message via GET /messages/{id}"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    <span className="hidden sm:inline">Details</span>
                  </button>
                </div>
              </div>

              <div className="text-sm text-text whitespace-pre-wrap break-words leading-relaxed">
                {msg.content}
              </div>

              {!isUser && (
                <CitationList
                  citations={msg.citations}
                  onSelectCitation={onSelectCitation}
                />
              )}
            </Card>
          );
        })}
      </div>

      {(hasPrev || hasNext) && (
        <div className="flex items-center justify-between pt-2">
          <Button
            variant="secondary"
            size="sm"
            disabled={!hasPrev}
            onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
          >
            Previous
          </Button>
          <Button
            variant="secondary"
            size="sm"
            disabled={!hasNext}
            onClick={() => setOffset(offset + PAGE_SIZE)}
          >
            Next
          </Button>
        </div>
      )}
    </div>
  );
}
