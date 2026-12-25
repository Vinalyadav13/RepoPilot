import {
  Code2,
  FileCode2,
  FolderTree,
  Search,
  ShieldCheck,
} from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AppLayout } from "../components/layout/AppLayout";
import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { RepoUrlInput } from "../components/ui/RepoUrlInput";
import { repoPilotApi } from "../services/repopilotApi";

const CAPABILITIES = [
  {
    icon: Code2,
    title: "AI-powered code understanding",
    description:
      "Ask natural-language questions about control flow, modules, and implementation details.",
  },
  {
    icon: Search,
    title: "Semantic code search",
    description:
      "AST-aware Python splitting and vector similarity search locate relevant functions fast.",
  },
  {
    icon: FileCode2,
    title: "Source-linked answers",
    description:
      "Every citation maps to verified file paths, line ranges, and pinned GitHub commit URLs.",
  },
  {
    icon: FolderTree,
    title: "Repository architecture overview",
    description:
      "Inspect directory responsibilities, key components, and dependencies in one structured view.",
  },
];

export function LandingPage() {
  const navigate = useNavigate();
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const handleAnalyzeRepo = async (repoUrl: string) => {
    setIsSubmitting(true);
    setSubmitError(null);
    try {
      const result = await repoPilotApi.ingestRepository({
        repo_url: repoUrl,
        reindex: false,
      });
      window.dispatchEvent(new Event("repopilot:data-changed"));
      navigate(`/repositories/${result.id}`);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to start repository ingestion.";
      setSubmitError(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <AppLayout title="New Repository">
      <div className="max-w-3xl mx-auto pt-4 sm:pt-10 pb-8 space-y-10">
        {/* Hero */}
        <section className="space-y-5">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="accent">RepoPilot</Badge>
            <Badge variant="neutral" mono>
              Read-only GitHub Analysis
            </Badge>
          </div>

          <div className="space-y-3">
            <h2 className="text-3xl sm:text-4xl font-semibold tracking-tight text-text leading-tight">
              Understand any GitHub repository with AI.
            </h2>
            <p className="text-base text-text-secondary leading-relaxed max-w-2xl">
              Explore codebases, ask technical questions, discover architecture, and get
              answers backed by actual source code.
            </p>
          </div>

          {/* Repository entry form */}
          <div className="pt-2 space-y-3">
            <RepoUrlInput
              onSubmitUrl={handleAnalyzeRepo}
              isSubmitting={isSubmitting}
              externalError={submitError}
            />
            <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-muted">
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-success" />
                Public repositories only — imported code is never executed
              </span>
              <Link
                to="/repositories"
                className="text-text-secondary hover:text-text underline underline-offset-4 transition-colors"
              >
                View indexed repositories
              </Link>
            </div>
          </div>
        </section>

        {/* Core capabilities */}
        <section aria-label="Core capabilities" className="space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
            What RepoPilot provides
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            {CAPABILITIES.map(({ icon: Icon, title, description }) => (
              <Card key={title} padding="md" className="flex items-start gap-3.5">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-elevated border border-border text-accent">
                  <Icon className="h-4 w-4" />
                </div>
                <div className="min-w-0 space-y-1">
                  <h4 className="text-sm font-medium text-text">{title}</h4>
                  <p className="text-xs text-text-secondary leading-relaxed">
                    {description}
                  </p>
                </div>
              </Card>
            ))}
          </div>
        </section>
      </div>
    </AppLayout>
  );
}
