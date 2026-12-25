import type { ReactNode } from "react";
import { useSidebarState } from "../../hooks/useSidebarState";
import type { BreadcrumbItem } from "../../types";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";

export interface AppLayoutProps {
  title: string;
  breadcrumbs?: BreadcrumbItem[];
  children: ReactNode;
}

export function AppLayout({ title, breadcrumbs, children }: AppLayoutProps) {
  const { collapsed, mobileOpen, toggleCollapsed, openMobile, closeMobile } =
    useSidebarState();

  return (
    <div className="min-h-screen flex bg-bg text-text">
      <Sidebar
        collapsed={collapsed}
        mobileOpen={mobileOpen}
        onToggleCollapse={toggleCollapsed}
        onCloseMobile={closeMobile}
      />

      <div className="flex-1 flex flex-col min-w-0">
        <Header
          title={title}
          breadcrumbs={breadcrumbs}
          onOpenMobileMenu={openMobile}
        />
        <main className="flex-1 w-full max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
          {children}
        </main>
      </div>
    </div>
  );
}
