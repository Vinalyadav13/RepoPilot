import { Lock, Server, Shield } from "lucide-react";
import { AppLayout } from "../components/layout/AppLayout";
import { Badge } from "../components/ui/Badge";
import { Card } from "../components/ui/Card";
import { API_BASE_URL } from "../services/config";

export function SettingsPage() {
  return (
    <AppLayout
      title="Settings"
      breadcrumbs={[{ label: "RepoPilot", to: "/" }, { label: "Settings" }]}
    >
      <div className="max-w-2xl space-y-5">
        <div>
          <h2 className="text-lg font-semibold text-text">Configuration</h2>
          <p className="text-sm text-text-secondary">
            Frontend connection settings and security boundaries for RepoPilot.
          </p>
        </div>

        <Card padding="md" className="space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-medium text-text">
              <Server className="h-4 w-4 text-accent" />
              <span>Backend API Endpoint</span>
            </div>
            <Badge variant="neutral" mono>
              VITE_API_BASE_URL
            </Badge>
          </div>
          <div className="rounded-lg border border-border bg-bg px-3 py-2 font-mono text-xs text-text break-all">
            {API_BASE_URL}
          </div>
          <p className="text-xs text-text-secondary">
            Configured via <code className="font-mono text-text">frontend/.env.local</code> or
            build environment variables. Default is{" "}
            <code className="font-mono text-text">http://localhost:8000</code>.
          </p>
        </Card>

        <Card padding="md" className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium text-text">
            <Lock className="h-4 w-4 text-success" />
            <span>API Keys &amp; Secrets</span>
          </div>
          <p className="text-xs text-text-secondary leading-relaxed">
            Gemini API credentials stay strictly in the backend <code className="font-mono text-text">.env</code>{" "}
            file and are never loaded or exposed in browser code.
          </p>
        </Card>

        <Card padding="md" className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium text-text">
            <Shield className="h-4 w-4 text-accent-secondary" />
            <span>Analysis Boundaries</span>
          </div>
          <ul className="space-y-1.5 text-xs text-text-secondary">
            <li>• Public GitHub repositories only</li>
            <li>• Read-only static inspection — imported code is never executed</li>
            <li>• Sensitive files (.env, keys, credentials) excluded during ingestion</li>
          </ul>
        </Card>
      </div>
    </AppLayout>
  );
}
