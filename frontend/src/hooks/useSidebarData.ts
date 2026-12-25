import { useCallback, useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { repoPilotApi } from "../services/repopilotApi";
import type { ConversationMessage, Repository } from "../types";

export interface SidebarData {
  repositories: Repository[];
  recentQuestions: ConversationMessage[];
  activeRepoId: string | undefined;
  loadingRepos: boolean;
  loadingConversations: boolean;
}

export function useSidebarData(): SidebarData {
  const { repoId } = useParams<{ repoId: string }>();
  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [recentQuestions, setRecentQuestions] = useState<ConversationMessage[]>([]);
  const [loadingRepos, setLoadingRepos] = useState<boolean>(true);
  const [loadingConversations, setLoadingConversations] = useState<boolean>(false);

  const loadRepos = useCallback(async () => {
    try {
      const res = await repoPilotApi.listRepositories();
      setRepositories(res.repositories.slice(0, 6));
    } catch {
      // Sidebar stays non-blocking if backend is offline.
      setRepositories([]);
    } finally {
      setLoadingRepos(false);
    }
  }, []);

  const loadActiveRepoConversations = useCallback(async (activeId: string | undefined) => {
    if (!activeId) {
      setRecentQuestions([]);
      return;
    }
    setLoadingConversations(true);
    try {
      const res = await repoPilotApi.listMessages(activeId, { limit: 30, offset: 0 });
      const userQuestions = res.messages
        .filter((m) => m.role === "user")
        .slice(-5)
        .reverse();
      setRecentQuestions(userQuestions);
    } catch {
      setRecentQuestions([]);
    } finally {
      setLoadingConversations(false);
    }
  }, []);

  useEffect(() => {
    void loadRepos();
  }, [loadRepos, repoId]);

  useEffect(() => {
    void loadActiveRepoConversations(repoId);
  }, [repoId, loadActiveRepoConversations]);

  useEffect(() => {
    const onDataChanged = () => {
      void loadRepos();
      void loadActiveRepoConversations(repoId);
    };
    window.addEventListener("repopilot:data-changed", onDataChanged);
    return () => window.removeEventListener("repopilot:data-changed", onDataChanged);
  }, [repoId, loadRepos, loadActiveRepoConversations]);

  return {
    repositories,
    recentQuestions,
    activeRepoId: repoId,
    loadingRepos,
    loadingConversations,
  };
}
