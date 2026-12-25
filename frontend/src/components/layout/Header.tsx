import { ChevronRight, Menu } from "lucide-react";
import { Link } from "react-router-dom";
import type { BreadcrumbItem } from "../../types";
import { Badge } from "../ui/Badge";

export interface HeaderProps {
  title: string;
  breadcrumbs?: BreadcrumbItem[];
  onOpenMobileMenu: () => void;
}

export function Header({ title, breadcrumbs = [], onOpenMobileMenu }: HeaderProps) {
  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-border bg-bg/95 backdrop-blur px-4 sm:px-6">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="lg:hidden inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-border bg-card text-text-secondary hover:text-text hover:bg-elevated cursor-pointer"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div className="min-w-0">
          {breadcrumbs.length > 0 && (
            <nav
              aria-label="Breadcrumb"
              className="flex items-center gap-1 text-xs text-muted truncate"
            >
              {breadcrumbs.map((crumb, idx) => (
                <span key={`${crumb.label}-${idx}`} className="inline-flex items-center gap-1 min-w-0">
                  {idx > 0 && <ChevronRight className="h-3 w-3 shrink-0" />}
                  {crumb.to ? (
                    <Link
                      to={crumb.to}
                      className="hover:text-text-secondary transition-colors truncate"
                    >
                      {crumb.label}
                    </Link>
                  ) : (
                    <span className="truncate font-mono text-text-secondary">{crumb.label}</span>
                  )}
                </span>
              ))}
            </nav>
          )}
          <h1 className="text-sm sm:text-base font-semibold text-text truncate">
            {title}
          </h1>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <Badge variant="neutral" mono className="hidden sm:inline-flex">
          Public Repos
        </Badge>
      </div>
    </header>
  );
}
