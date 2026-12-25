import type { InputHTMLAttributes, ReactNode } from "react";
import { cn } from "../../utils/cn";

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label?: string;
  hint?: string;
  error?: string;
  leftIcon?: ReactNode;
  rightSlot?: ReactNode;
}

export function Input({
  label,
  hint,
  error,
  leftIcon,
  rightSlot,
  id,
  className,
  ...props
}: InputProps) {
  const inputId = id ?? props.name;

  return (
    <div className="w-full space-y-1.5">
      {label && (
        <label
          htmlFor={inputId}
          className="block text-xs font-medium text-text-secondary tracking-wide"
        >
          {label}
        </label>
      )}
      <div
        className={cn(
          "flex items-center rounded-lg border bg-card transition-colors duration-150",
          error
            ? "border-error/70 focus-within:border-error focus-within:ring-2 focus-within:ring-error/25"
            : "border-border focus-within:border-accent/80 focus-within:ring-2 focus-within:ring-accent/20"
        )}
      >
        {leftIcon && (
          <span className="pl-3 text-muted flex items-center shrink-0">
            {leftIcon}
          </span>
        )}
        <input
          id={inputId}
          className={cn(
            "w-full bg-transparent px-3 py-2 text-sm text-text placeholder:text-muted outline-none min-w-0",
            leftIcon ? "pl-2.5" : "",
            className
          )}
          {...props}
        />
        {rightSlot && <div className="pr-1.5 flex items-center shrink-0">{rightSlot}</div>}
      </div>
      {error ? (
        <p className="text-xs text-error" role="alert">
          {error}
        </p>
      ) : hint ? (
        <p className="text-xs text-muted">{hint}</p>
      ) : null}
    </div>
  );
}
