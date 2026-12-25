export function cn(...classes: Array<string | false | null | undefined>): string {
  return classes.filter(Boolean).join(" ");
}

const GITHUB_URL_PATTERN =
  /^https:\/\/github\.com\/([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))\/([A-Za-z0-9._-]{1,100})(?:\.git)?\/?$/i;

export interface ParsedGitHubInput {
  valid: boolean;
  owner?: string;
  name?: string;
  error?: string;
}

export function validateGitHubRepoInput(raw: string): ParsedGitHubInput {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { valid: false, error: "Enter a public GitHub repository URL." };
  }
  if (/\s/.test(trimmed)) {
    return { valid: false, error: "Repository URL must not contain spaces." };
  }
  const match = GITHUB_URL_PATTERN.exec(trimmed);
  if (!match) {
    return {
      valid: false,
      error: "Use format https://github.com/owner/repository",
    };
  }
  const [, owner, rawName] = match;
  const name = rawName.replace(/\.git$/i, "");
  if (name === "." || name === "..") {
    return { valid: false, error: "Invalid repository name." };
  }
  return { valid: true, owner, name };
}
