import { MessageSquarePlus, Send, ShieldCheck } from "lucide-react";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
} from "react";
import { repoPilotApi } from "../../services/repopilotApi";
import type { Citation, ConversationMessage } from "../../types";
import { formatTimestamp } from "../../utils/repoStatus";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { Card } from "../ui/Card";
import { EmptyState } from "../ui/EmptyState";
import { ErrorState } from "../ui/ErrorState";
import { LoadingIndicator } from "../ui/LoadingIndicator";
import { CitationList } from "./CitationList";

export interface ChatSectionProps {
  repoId: string;
  isReady: boolean;
  onSelectCitation: (citation: Citation) => void;
}

function getOrCreateSessionId(repoId: string): string {
  const storageKey = `repopilot_session_${repoId}`;
  try {
    const existing = window.sessionStorage.getItem(storageKey);
    if (existing && /^[A-Za-z0-9_-]{1,64}$/.test(existing)) {
      return existing;
    }
    const created = `sess_${Date.now().toString(36)}`;
    window.sessionStorage.setItem(storageKey, created);
    return created;
  } catch {
    return "default";
  }
}

function createNewSessionId(repoId: string): string {
  const created = `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  try {
    window.sessionStorage.setItem(`repopilot_session_${repoId}`, created);
  } catch {
    // Ignore storage quota errors.
  }
  return created;
}

export function ChatSection({
  repoId,
  isReady,
  onSelectCitation,
}: ChatSectionProps) {
  const [sessionId, setSessionId] = useState<string>(() => getOrCreateSessionId(repoId));
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [loadingHistory, setLoadingHistory] = useState<boolean>(false);
  const [question, setQuestion] = useState<string>("");
  const [sending, setSending] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setSessionId(getOrCreateSessionId(repoId));
    setQuestion("");
    setError(null);
  }, [repoId]);

  const loadSessionMessages = useCallback(async () => {
    if (!isReady) return;
    setLoadingHistory(true);
    try {
      const hist = await repoPilotApi.listMessages(repoId, {
        sessionId,
        limit: 100,
        offset: 0,
      });
      setMessages(hist.messages);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load current conversation."
      );
    } finally {
      setLoadingHistory(false);
    }
  }, [repoId, sessionId, isReady]);

  useEffect(() => {
    if (isReady) {
      void loadSessionMessages();
    } else {
      setMessages([]);
    }
  }, [isReady, loadSessionMessages]);

  useEffect(() => {
    if (messages.length > 0 && typeof bottomRef.current?.scrollIntoView === "function") {
      bottomRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages.length, sending]);

  const handleStartNewSession = () => {
    if (sending) return;
    const nextId = createNewSessionId(repoId);
    setSessionId(nextId);
    setMessages([]);
    setError(null);
  };

  const submitQuestion = async () => {
    const trimmed = question.trim();
    if (!trimmed || !isReady || sending) return;

    setSending(true);
    setError(null);

    try {
      const res = await repoPilotApi.askQuestion(repoId, {
        question: trimmed,
        session_id: sessionId,
      });

      const nowIso = new Date().toISOString();
      const userMsg: ConversationMessage = {
        id: res.user_message_id ?? `u_${Date.now()}`,
        repository_id: res.repository_id,
        session_id: res.session_id,
        role: "user",
        content: res.question,
        commit_sha: null,
        grounded: null,
        model: null,
        created_at: nowIso,
        citations: [],
      };
      const assistantMsg: ConversationMessage = {
        id: res.assistant_message_id ?? `a_${Date.now()}`,
        repository_id: res.repository_id,
        session_id: res.session_id,
        role: "assistant",
        content: res.answer,
        commit_sha: null,
        grounded: res.grounded,
        model: res.model,
        created_at: nowIso,
        citations: res.citations,
      };

      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setQuestion("");
      window.dispatchEvent(new Event("repopilot:data-changed"));
    } catch (err) {
      // Preserve user's question in input so they can retry effortlessly.
      setError(err instanceof Error ? err.message : "Failed to get answer from RepoPilot.");
    } finally {
      setSending(false);
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitQuestion();
    }
  };

  return (
    <div className="space-y-4">
      {/* Session bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs text-muted">
          <span>Session</span>
          <Badge variant="neutral" mono>
            {sessionId}
          </Badge>
        </div>
        <Button
          variant="secondary"
          size="sm"
          disabled={sending || !isReady}
          onClick={handleStartNewSession}
          leftIcon={<MessageSquarePlus className="h-3.5 w-3.5" />}
        >
          New Chat Session
        </Button>
      </div>

      {/* Messages container */}
      <Card padding="md" className="min-h-[340px] max-h-[560px] overflow-y-auto space-y-4">
        {!isReady ? (
          <EmptyState
            icon={<ShieldCheck className="h-5 w-5" />}
            title="Chat disabled until indexing finishes"
            description="Wait until repository status reaches Ready before asking questions."
          />
        ) : loadingHistory ? (
          <div className="py-12 flex justify-center">
            <LoadingIndicator label="Loading conversation..." />
          </div>
        ) : messages.length === 0 ? (
          <EmptyState
            title="Ask a question about this codebase"
            description="Example: Explain the architecture, how validation works, or where main entry points live."
          />
        ) : (
          <div className="space-y-4">
            {messages.map((msg) => {
              const isUser = msg.role === "user";
              return (
                <div
                  key={msg.id}
                  className={`flex ${isUser ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`rounded-xl px-4 py-3 text-sm leading-relaxed max-w-full sm:max-w-[85%] ${
                      isUser
                        ? "bg-accent/15 border border-accent/30 text-text"
                        : "bg-elevated border border-border text-text w-full sm:w-auto"
                    }`}
                  >
                    <div className="flex flex-wrap items-center gap-2 mb-1.5 text-[11px] text-muted">
                      <span className="font-semibold text-text-secondary">
                        {isUser ? "You" : "RepoPilot"}
                      </span>
                      {!isUser && typeof msg.grounded === "boolean" && (
                        <Badge variant={msg.grounded ? "success" : "warning"}>
                          {msg.grounded ? "Grounded" : "Limited Context"}
                        </Badge>
                      )}
                      {!isUser && msg.model && (
                        <span className="font-mono">{msg.model}</span>
                      )}
                      <span>{formatTimestamp(msg.created_at)}</span>
                    </div>

                    <div className="whitespace-pre-wrap break-words text-text">
                      {msg.content}
                    </div>

                    {!isUser && (
                      <CitationList
                        citations={msg.citations}
                        onSelectCitation={onSelectCitation}
                      />
                    )}
                  </div>
                </div>
              );
            })}

            {sending && (
              <div className="flex justify-start">
                <div className="rounded-xl border border-border bg-elevated px-4 py-3">
                  <LoadingIndicator size="sm" label="Retrieving code and generating answer..." />
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </Card>

      {error && (
        <ErrorState
          title="Question failed"
          message={error}
          action={
            question.trim() ? (
              <Button variant="secondary" size="sm" onClick={() => void submitQuestion()}>
                Retry Question
              </Button>
            ) : undefined
          }
        />
      )}

      {/* Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void submitQuestion();
        }}
        className="rounded-xl border border-border bg-card p-3 space-y-2 focus-within:border-accent/80 transition-colors"
      >
        <textarea
          aria-label="Ask a question about this repository"
          rows={3}
          value={question}
          disabled={!isReady || sending}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            isReady
              ? "Ask a question about this repository... (Enter to send, Shift+Enter for newline)"
              : "Repository must be Ready before asking questions."
          }
          className="w-full resize-none bg-transparent text-sm text-text placeholder:text-muted outline-none disabled:opacity-50"
        />
        <div className="flex items-center justify-between gap-2 pt-1 border-t border-border/60">
          <span className="text-[11px] text-muted">
            Answers cite verified backend metadata only.
          </span>
          <Button
            type="submit"
            size="sm"
            disabled={!isReady || sending || !question.trim()}
            rightIcon={<Send className="h-3.5 w-3.5" />}
          >
            {sending ? "Sending..." : "Send"}
          </Button>
        </div>
      </form>
    </div>
  );
}
