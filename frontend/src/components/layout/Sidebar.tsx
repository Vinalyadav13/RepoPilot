import {
  ChevronLeft,
  ChevronRight,
  FolderGit2,
  MessageSquare,
  Plus,
  Settings,
  Terminal,
  X,
} from "lucide-react";
import { NavLink, useNavigate } from "react-router-dom";
import { useSidebarData } from "../../hooks/useSidebarData";
import type { RepoStatus } from "../../types";
import { cn } from "../../utils/cn";

export interface SidebarProps {
  collapsed: boolean;
  mobileOpen: boolean;
  onToggleCollapse: () => void;
  onCloseMobile: () => void;
}

function statusDotClass(status: RepoStatus): string {
  switch (status) {
    case "ready":
      return "bg-success";
    case "failed":
      return "bg-error";
    default:
      return "bg-accent animate-pulse";
  }
}

export function Sidebar({
  collapsed,
  mobileOpen,
  onToggleCollapse,
  onCloseMobile,
}: SidebarProps) {
  const navigate = useNavigate();
  const {
    repositories,
    recentQuestions,
    activeRepoId,
    loadingRepos,
    loadingConversations,
  } = useSidebarData();

  const handleNewRepo = () => {
    navigate("/");
    onCloseMobile();
  };

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    cn(
      "flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm font-medium transition-colors duration-150",
      isActive
        ? "bg-elevated text-text border border-border"
        : "text-text-secondary hover:text-text hover:bg-elevated/60 border border-transparent",
      collapsed && "lg:justify-center lg:px-2"
    );

  const sidebarContent = (
    <div className="flex h-full flex-col bg-sidebar border-r border-border select-none">
      {/* Brand header */}
      <div
        className={cn(
          "flex h-14 items-center border-b border-border px-3",
          collapsed ? "lg:justify-center" : "justify-between"
        )}
      >
        <NavLink
          to="/"
          onClick={onCloseMobile}
          className={cn(
            "flex items-center gap-2.5 min-w-0",
            collapsed && "lg:justify-center"
          )}
        >
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent/15 border border-accent/30 text-accent">
            <Terminal className="h-4 w-4" />
          </span>
          <span
            className={cn(
              "text-sm font-semibold tracking-tight text-text truncate",
              collapsed && "lg:hidden"
            )}
          >
            RepoPilot
          </span>
        </NavLink>

        {/* Desktop collapse button */}
        <button
          type="button"
          onClick={onToggleCollapse}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          className={cn(
            "hidden lg:inline-flex h-7 w-7 items-center justify-center rounded-md text-text-secondary hover:text-text hover:bg-elevated transition-colors cursor-pointer",
            collapsed && "lg:hidden"
          )}
        >
          <ChevronLeft className="h-4 w-4" />
        </button>

        {/* Mobile close button */}
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close navigation menu"
          className="lg:hidden inline-flex h-8 w-8 items-center justify-center rounded-md text-text-secondary hover:text-text hover:bg-elevated cursor-pointer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Primary New Repository action */}
      <div className="p-3">
        <button
          type="button"
          onClick={handleNewRepo}
          title="New Repository"
          className={cn(
            "flex w-full items-center justify-center gap-2 rounded-lg bg-accent px-3 py-2 text-sm font-medium text-white hover:bg-accent-hover transition-colors cursor-pointer",
            collapsed && "lg:px-0"
          )}
        >
          <Plus className="h-4 w-4 shrink-0" />
          <span className={cn(collapsed && "lg:hidden")}>New Repository</span>
        </button>
      </div>

      {/* Primary navigation */}
      <nav aria-label="Primary navigation" className="px-3 space-y-1">
        <NavLink to="/repositories" end onClick={onCloseMobile} className={navLinkClass}>
          <FolderGit2 className="h-4 w-4 shrink-0" />
          <span className={cn("truncate", collapsed && "lg:hidden")}>Repositories</span>
        </NavLink>
        <NavLink to="/settings" onClick={onCloseMobile} className={navLinkClass}>
          <Settings className="h-4 w-4 shrink-0" />
          <span className={cn("truncate", collapsed && "lg:hidden")}>Settings</span>
        </NavLink>
      </nav>

      {/* Real Recent Repositories & Active Repo Conversations */}
      <div
        className={cn(
          "mt-5 flex-1 overflow-y-auto px-3 space-y-5",
          collapsed && "lg:hidden"
        )}
      >
        <section aria-label="Recent repositories">
          <div className="flex items-center justify-between px-2 mb-2">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-muted">
              Recent Repositories
            </h2>
          </div>

          {loadingRepos ? (
            <p className="px-2 text-xs text-muted">Loading...</p>
          ) : repositories.length === 0 ? (
            <div className="rounded-lg border border-dashed border-border px-3 py-2.5 text-xs text-muted">
              No repositories indexed yet.
            </div>
          ) : (
            <ul className="space-y-1">
              {repositories.map((repo) => (
                <li key={repo.id}>
                  <NavLink
                    to={`/repositories/${repo.id}`}
                    onClick={onCloseMobile}
                    className={({ isActive }) =>
                      cn(
                        "flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs transition-colors",
                        isActive
                          ? "bg-elevated text-text border border-border"
                          : "text-text-secondary hover:text-text hover:bg-elevated/60 border border-transparent"
                      )
                    }
                  >
                    <span
                      className={cn("h-2 w-2 rounded-full shrink-0", statusDotClass(repo.status))}
                      title={`Status: ${repo.status}`}
                    />
                    <span className="font-mono truncate">
                      {repo.owner}/{repo.name}
                    </span>
                  </NavLink>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section aria-label="Recent conversations">
          <div className="flex items-center justify-between px-2 mb-2">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-muted">
              Recent Conversations
            </h2>
          </div>

          {!activeRepoId ? (
            <div className="flex items-start gap-2 rounded-lg border border-dashed border-border px-3 py-2.5 text-xs text-muted">
              <MessageSquare className="h-3.5 w-3.5 mt-0.5 shrink-0" />
              <span>Open a repository workspace to view its recent questions.</span>
            </div>
          ) : loadingConversations ? (
            <p className="px-2 text-xs text-muted">Loading...</p>
          ) : recentQuestions.length === 0 ? (
            <div className="flex items-start gap-2 rounded-lg border border-dashed border-border px-3 py-2.5 text-xs text-muted">
              <MessageSquare className="h-3.5 w-3.5 mt-0.5 shrink-0" />
              <span>No questions asked in this repository yet.</span>
            </div>
          ) : (
            <ul className="space-y-1">
              {recentQuestions.map((msg) => (
                <li key={msg.id}>
                  <button
                    type="button"
                    onClick={() => {
                      navigate(`/repositories/${activeRepoId}?tab=history`);
                      onCloseMobile();
                    }}
                    title={msg.content}
                    className="w-full text-left flex items-start gap-2 rounded-lg px-2.5 py-1.5 text-xs text-text-secondary hover:text-text hover:bg-elevated/60 transition-colors cursor-pointer"
                  >
                    <MessageSquare className="h-3.5 w-3.5 mt-0.5 shrink-0 text-muted" />
                    <span className="line-clamp-2 break-words">{msg.content}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>

      {/* Footer expand toggle when collapsed */}
      <div className="mt-auto border-t border-border p-3">
        {collapsed ? (
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label="Expand sidebar"
            title="Expand sidebar"
            className="hidden lg:flex w-full h-8 items-center justify-center rounded-lg text-text-secondary hover:text-text hover:bg-elevated transition-colors cursor-pointer"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        ) : (
          <div className="flex items-center justify-between px-1 text-xs text-muted">
            <span className="font-mono">v0.1.0-mvp</span>
            <span>Read-only RAG</span>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-[1px] lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        aria-label="Mobile navigation"
        className={cn(
          "fixed inset-y-0 left-0 z-50 w-64 transform transition-transform duration-200 ease-out lg:hidden",
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        )}
      >
        {sidebarContent}
      </aside>

      <aside
        aria-label="Desktop navigation"
        className={cn(
          "hidden lg:block shrink-0 transition-[width] duration-200 ease-out h-screen sticky top-0",
          collapsed ? "w-16" : "w-64"
        )}
      >
        {sidebarContent}
      </aside>
    </>
  );
}
