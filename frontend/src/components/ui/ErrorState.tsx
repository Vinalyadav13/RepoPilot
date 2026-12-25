import { AlertCircle } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "../../utils/cn";

export interface ErrorStateProps {
  title?: string;
  message: string;
  action?: ReactNode;
  className?: string;
}

export function ErrorState({
  title = "Something went wrong",
  message,
  action,
  className,
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className={cn(
        "flex items-start gap-3 rounded-xl border border-error/30 bg-error/10 p-4",
        className
      )}
    >
      <AlertCircle className="h-5 w-5 text-error shrink-0 mt-0.5" />
      <div className="min-w-0 flex-1">
        <p className="text-sm font-medium text-text">{title}</p>
        <p className="mt-1 text-sm text-text-secondary">{message}</p>
        {action && <div className="mt-3">{action}</div>}
      </div>
    </div>
  );
}
