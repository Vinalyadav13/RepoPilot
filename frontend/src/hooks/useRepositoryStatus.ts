import { useCallback, useEffect, useRef, useState } from "react";
import { ApiClientError } from "../services/apiClient";
import { repoPilotApi } from "../services/repopilotApi";
import type { Repository } from "../types";
import { isIngestionActive } from "../utils/repoStatus";

const POLL_INTERVAL_MS = 2500;

export interface UseRepositoryStatusResult {
  repository: Repository | null;
  loading: boolean;
  error: string | null;
  errorCode: string | null;
  refresh: () => Promise<void>;
}

export function useRepositoryStatus(repoId: string | undefined): UseRepositoryStatusResult {
  const [repository, setRepository] = useState<Repository | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [errorCode, setErrorCode] = useState<string | null>(null);

  const requestIdRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);

  const clearScheduledPoll = useCallback(() => {
    if (timerRef.current !== null) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const fetchStatus = useCallback(
    async (isInitial: boolean) => {
      if (!repoId) {
        setLoading(false);
        return;
      }

      clearScheduledPoll();
      abortRef.current?.abort();

      const reqId = ++requestIdRef.current;
      const controller = new AbortController();
      abortRef.current = controller;

      if (isInitial) {
        setLoading(true);
        setError(null);
        setErrorCode(null);
      }

      try {
        const data = await repoPilotApi.getRepository(repoId, controller.signal);
        if (!mountedRef.current || reqId !== requestIdRef.current) return;

        setRepository(data);
        setError(null);
        setErrorCode(null);

        if (isIngestionActive(data.status)) {
          clearScheduledPoll();
          timerRef.current = setTimeout(() => {
            void fetchStatus(false);
          }, POLL_INTERVAL_MS);
        } else {
          // Terminal state reached ('ready' or 'failed') -> notify sidebar & stop polling.
          window.dispatchEvent(new Event("repopilot:data-changed"));
        }
      } catch (err) {
        if (!mountedRef.current || reqId !== requestIdRef.current) return;
        if (err instanceof ApiClientError && err.errorCode === "REQUEST_ABORTED") {
          return;
        }
        const message =
          err instanceof Error ? err.message : "Failed to load repository status.";
        const code = err instanceof ApiClientError ? err.errorCode : "UNKNOWN_ERROR";
        setError(message);
        setErrorCode(code);
      } finally {
        if (mountedRef.current && reqId === requestIdRef.current && isInitial) {
          setLoading(false);
        }
      }
    },
    [repoId, clearScheduledPoll]
  );

  const refresh = useCallback(async () => {
    clearScheduledPoll();
    await fetchStatus(true);
  }, [clearScheduledPoll, fetchStatus]);

  useEffect(() => {
    mountedRef.current = true;
    setRepository(null);
    void fetchStatus(true);

    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
      clearScheduledPoll();
      abortRef.current?.abort();
    };
  }, [repoId, fetchStatus, clearScheduledPoll]);

  return {
    repository,
    loading,
    error,
    errorCode,
    refresh,
  };
}
