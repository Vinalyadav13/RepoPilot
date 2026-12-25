import { ArrowRight, GitBranch, Loader2 } from "lucide-react";
import { useState, type FormEvent } from "react";
import { cn, validateGitHubRepoInput } from "../../utils/cn";
import { Button } from "./Button";

export interface RepoUrlInputProps {
  onSubmitUrl: (url: string) => Promise<void> | void;
  buttonLabel?: string;
  placeholder?: string;
  disabled?: boolean;
  isSubmitting?: boolean;
  externalError?: string | null;
  className?: string;
}

export function RepoUrlInput({
  onSubmitUrl,
  buttonLabel = "Analyze Repository",
  placeholder = "https://github.com/owner/repository",
  disabled = false,
  isSubmitting = false,
  externalError = null,
  className,
}: RepoUrlInputProps) {
  const [value, setValue] = useState("");
  const [validationError, setValidationError] = useState<string | null>(null);

  const displayError = validationError ?? externalError;
  const isBusy = disabled || isSubmitting;

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isBusy) return;

    const parsed = validateGitHubRepoInput(value);
    if (!parsed.valid) {
      setValidationError(parsed.error ?? "Enter a valid public GitHub repository URL.");
      return;
    }

    setValidationError(null);
    const normalized = `https://github.com/${parsed.owner}/${parsed.name}`;
    await onSubmitUrl(normalized);
  };

  return (
    <div className={cn("w-full", className)}>
      <form
        onSubmit={handleSubmit}
        noValidate
        className={cn(
          "flex flex-col sm:flex-row items-stretch sm:items-center gap-2 rounded-xl border bg-card p-2 transition-colors duration-150",
          displayError
            ? "border-error/70 focus-within:border-error"
            : "border-border focus-within:border-accent/80"
        )}
      >
        <div className="flex items-center flex-1 min-w-0 px-2">
          <GitBranch className="h-4 w-4 text-muted shrink-0 mr-2.5" />
          <input
            type="url"
            name="repo_url"
            aria-label="GitHub repository URL"
            value={value}
            onChange={(e) => {
              setValue(e.target.value);
              if (validationError) setValidationError(null);
            }}
            placeholder={placeholder}
            disabled={isBusy}
            className="w-full bg-transparent py-2 text-sm font-mono text-text placeholder:text-muted outline-none min-w-0"
          />
        </div>
        <Button
          type="submit"
          size="lg"
          disabled={isBusy}
          rightIcon={
            isSubmitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <ArrowRight className="h-4 w-4" />
            )
          }
          className="w-full sm:w-auto"
        >
          {isSubmitting ? "Starting..." : buttonLabel}
        </Button>
      </form>

      {displayError && (
        <p className="mt-2 text-xs text-error" role="alert">
          {displayError}
        </p>
      )}
    </div>
  );
}
