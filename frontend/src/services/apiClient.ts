import { API_BASE_URL } from "./config";
import type { ApiErrorPayload } from "../types";

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorCode: string;

  constructor(message: string, status: number, errorCode = "REQUEST_FAILED") {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.errorCode = errorCode;
  }
}

export interface RequestOptions extends Omit<RequestInit, "body"> {
  body?: unknown;
  timeoutMs?: number;
}

const DEFAULT_TIMEOUT_MS = 30_000;

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { body, headers, timeoutMs = DEFAULT_TIMEOUT_MS, signal, ...rest } = options;
  const url = `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;

  const controller = new AbortController();
  let timedOut = false;
  const timeoutId = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      controller.abort();
    } else {
      signal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  let response: Response;
  try {
    response = await fetch(url, {
      ...rest,
      signal: controller.signal,
      headers: {
        ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
        ...headers,
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch (err) {
    if (timedOut) {
      throw new ApiClientError(
        "The request timed out. Please try again.",
        504,
        "REQUEST_TIMEOUT"
      );
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError("Request was cancelled.", 0, "REQUEST_ABORTED");
    }
    throw new ApiClientError(
      `Unable to reach RepoPilot backend at ${API_BASE_URL}. Ensure the FastAPI server is running.`,
      0,
      "NETWORK_ERROR"
    );
  } finally {
    clearTimeout(timeoutId);
    if (signal) {
      signal.removeEventListener("abort", onExternalAbort);
    }
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const contentType = response.headers.get("content-type") ?? "";
  const isJson = contentType.includes("application/json");
  let payload: unknown = null;
  if (isJson) {
    try {
      payload = await response.json();
    } catch {
      throw new ApiClientError(
        "Received an invalid JSON response from the backend.",
        response.status,
        "INVALID_API_RESPONSE"
      );
    }
  }

  if (!response.ok) {
    const errPayload = payload as Partial<ApiErrorPayload> | null;
    const message =
      errPayload?.detail || `Request failed with status ${response.status}.`;
    const code = errPayload?.error_code || `HTTP_${response.status}`;
    throw new ApiClientError(message, response.status, code);
  }

  if (isJson && payload === null) {
    throw new ApiClientError(
      "Received an empty response from the backend.",
      response.status,
      "INVALID_API_RESPONSE"
    );
  }

  return payload as T;
}
