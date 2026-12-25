import { Loader2 } from "lucide-react";
import { cn } from "../../utils/cn";

export interface LoadingIndicatorProps {
  label?: string;
  size?: "sm" | "md" | "lg";
  className?: string;
}

const SIZE_CLASSES = {
  sm: "h-3.5 w-3.5",
  md: "h-5 w-5",
  lg: "h-7 w-7",
};

export function LoadingIndicator({
  label = "Loading...",
  size = "md",
  className,
}: LoadingIndicatorProps) {
  return (
    <div
      className={cn("inline-flex items-center gap-2.5 text-sm text-text-secondary", className)}
      role="status"
      aria-live="polite"
    >
      <Loader2 className={cn("animate-spin text-accent shrink-0", SIZE_CLASSES[size])} />
      {label && <span>{label}</span>}
    </div>
  );
}
