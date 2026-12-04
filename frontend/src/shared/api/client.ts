import type { components } from "./schema";

export type Reading = components["schemas"]["Reading"];
export type StudySummary = components["schemas"]["StudySummary"];
export type Me = components["schemas"]["Me"];
export type Health = components["schemas"]["Health"];
export type ActiveModel = components["schemas"]["ActiveModel"];
export type ResultTable = components["schemas"]["ResultTable"];

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

function csrfToken(): string {
  const match = document.cookie.match(/(?:^|;\s*)csrftoken=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : "";
}

const FRIENDLY: Record<number, string> = {
  413: "The file is too large.",
  429: "Too many readings from this address. Wait a minute, then try again.",
  503: "The model is not available right now.",
};

export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const headers = new Headers(init.headers);
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) headers.set("X-CSRFToken", csrfToken());
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const res = await fetch(path, { ...init, headers, credentials: "same-origin" });
  if (!res.ok) {
    let detail = FRIENDLY[res.status] ?? `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (body && typeof body === "object") detail = Object.values(body).flat().join(" ") || detail;
    } catch {
      /* not JSON (for example nginx's 429 page) */
    }
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

export const api = {
  me: () => request<Me>("/api/auth/me/"),
  login: (username: string, password: string) =>
    request<Me>("/api/auth/login/", { method: "POST", body: JSON.stringify({ username, password }) }),
  logout: () => request<void>("/api/auth/logout/", { method: "POST" }),
  health: () => request<Health>("/api/health/").catch((e: ApiError) => {
    if (e.status === 503) return { status: "degraded", database: true, model_service: false, active_model: null, detail: e.message } as Health;
    throw e;
  }),
  activeModel: () => request<ActiveModel>("/api/models/active/"),
  results: () => request<ResultTable[]>("/api/results/"),
  studies: () => request<StudySummary[]>("/api/studies/"),
  study: (id: string) => request<Reading>(`/api/studies/${id}/`),
  deleteStudy: (id: string) => request<void>(`/api/studies/${id}/`, { method: "DELETE" }),
  read: (file: File, store: boolean, label = "") => {
    const form = new FormData();
    form.append("file", file);
    if (store && label) form.append("label", label);
    return request<Reading>(store ? "/api/studies/" : "/api/read/", { method: "POST", body: form });
  },
};

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
