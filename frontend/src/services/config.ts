const rawBaseUrl = import.meta.env.VITE_API_BASE_URL as string | undefined;

export const API_BASE_URL = (rawBaseUrl?.trim() || "http://localhost:8000").replace(/\/+$/, "");

export const APP_CONFIG = {
  appName: "RepoPilot",
  apiBaseUrl: API_BASE_URL,
  defaultSessionId: "default",
} as const;
