import type {
  AuditCategory,
  AuditResponse,
  ContactItem,
  CreationItem,
  ExpenseItem,
  HealthResponse,
  LlmSettings,
  LlmSettingsUpdate,
  LogEntry,
  ReminderItem,
  TodoItem,
  TurnResponse,
} from "../types";

const REQUEST_TIMEOUT_MS = 30000;

function normalizeBaseUrl(serverUrl: string): string {
  let cleaned = serverUrl.trim();
  while (cleaned.endsWith("/")) {
    cleaned = cleaned.slice(0, -1);
  }
  return cleaned;
}

function buildAuthHeaders(apiKey: string): Record<string, string> {
  const trimmed = apiKey.trim();
  return trimmed ? { "X-API-Key": trimmed } : {};
}

function formatHttpError(status: number, rawBody: string): string {
  if (status === 502 || status === 503 || status === 504) {
    return `Server unreachable (HTTP ${status}). Make sure assistant-api is running on port 8000.`;
  }
  if (status === 401) {
    return "Invalid or missing API key (HTTP 401). Check Settings.";
  }
  const trimmed = rawBody.trim();
  if (!trimmed || trimmed.startsWith("<")) {
    return `Server error (HTTP ${status})`;
  }
  try {
    const parsed = JSON.parse(trimmed) as {
      detail?: string | Array<{ loc?: Array<string | number>; msg?: string }>;
    };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return `${parsed.detail.trim()} (HTTP ${status})`;
    }
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      const first = parsed.detail[0];
      const field = Array.isArray(first.loc) ? String(first.loc[first.loc.length - 1] ?? "") : "";
      const msg = typeof first.msg === "string" ? first.msg : trimmed;
      return field ? `${field}: ${msg} (HTTP ${status})` : `${msg} (HTTP ${status})`;
    }
  } catch {
    // Non-JSON response body
  }
  return `Server error (${status}): ${trimmed.slice(0, 160)}`;
}

async function apiJson<T>(
  serverUrl: string,
  apiKey: string,
  path: string,
  init?: RequestInit
): Promise<T> {
  const baseUrl = normalizeBaseUrl(serverUrl);
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...buildAuthHeaders(apiKey),
  };
  if (init?.headers) {
    Object.assign(headers, init.headers);
  }

  const controller = new AbortController();
  const externalSignal = init?.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  const timer = setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch(`${baseUrl}${path}`, {
      ...init,
      headers,
      signal: controller.signal,
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(formatHttpError(response.status, detail));
    }
    return (await response.json()) as T;
  } finally {
    clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

export async function checkHealth(serverUrl: string): Promise<HealthResponse> {
  const baseUrl = normalizeBaseUrl(serverUrl);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);

  try {
    const response = await fetch(`${baseUrl}/health`, {
      method: "GET",
      signal: controller.signal,
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(formatHttpError(response.status, detail));
    }
    return (await response.json()) as HealthResponse;
  } finally {
    clearTimeout(timer);
  }
}

export async function sendVoiceTurn(params: {
  serverUrl: string;
  apiKey: string;
  audioUri: string;
  sessionId?: string;
  languageMode?: string;
  voiceGender?: "male" | "female";
}): Promise<TurnResponse> {
  const baseUrl = normalizeBaseUrl(params.serverUrl);
  const formData = new FormData();

  const filename = params.audioUri.split("/").pop() || "recording.m4a";
  const ext = filename.split(".").pop()?.toLowerCase() || "m4a";
  const mimeType = ext === "wav" ? "audio/wav" : "audio/mp4";

  formData.append("file", {
    uri: params.audioUri,
    name: filename,
    type: mimeType,
  } as unknown as Blob);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const session = encodeURIComponent(params.sessionId || "mobile-default");
  const langMode = encodeURIComponent(params.languageMode || "auto");
  const voiceParam = params.voiceGender ? `&voice=${encodeURIComponent(params.voiceGender)}` : "";

  try {
    const response = await fetch(
      `${baseUrl}/api/v1/turn?include_audio=true&session_id=${session}&language_mode=${langMode}${voiceParam}`,
      {
        method: "POST",
        headers: {
          ...buildAuthHeaders(params.apiKey),
        },
        body: formData,
        signal: controller.signal,
      }
    );

    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(formatHttpError(response.status, detail));
    }

    return (await response.json()) as TurnResponse;
  } finally {
    clearTimeout(timer);
  }
}

export function sendTextTurn(params: {
  serverUrl: string;
  apiKey: string;
  text: string;
  sessionId?: string;
  languageMode?: string;
  voiceGender?: "male" | "female";
}): Promise<TurnResponse> {
  return apiJson<TurnResponse>(params.serverUrl, params.apiKey, "/api/v1/chat", {
    method: "POST",
    body: JSON.stringify({
      text: params.text,
      include_audio: true,
      session_id: params.sessionId || "mobile-default",
      language_mode: params.languageMode || "auto",
      voice: params.voiceGender || "female",
    }),
  });
}

export function fetchTodos(serverUrl: string, apiKey: string): Promise<TodoItem[]> {
  return apiJson<TodoItem[]>(serverUrl, apiKey, "/api/v1/todos");
}

export function createTodo(serverUrl: string, apiKey: string, title: string): Promise<TodoItem> {
  return apiJson<TodoItem>(serverUrl, apiKey, "/api/v1/todos", {
    method: "POST",
    body: JSON.stringify({ title }),
  });
}

export function toggleTodo(
  serverUrl: string,
  apiKey: string,
  id: number,
  done: boolean
): Promise<unknown> {
  return apiJson(serverUrl, apiKey, `/api/v1/todos/${id}`, {
    method: "PATCH",
    body: JSON.stringify({ done }),
  });
}

function deleteResource(
  serverUrl: string,
  apiKey: string,
  resource: string,
  id: number
): Promise<unknown> {
  return apiJson(serverUrl, apiKey, `/api/v1/${resource}/${id}`, { method: "DELETE" });
}

export function deleteTodo(serverUrl: string, apiKey: string, id: number): Promise<unknown> {
  return deleteResource(serverUrl, apiKey, "todos", id);
}

export function fetchReminders(serverUrl: string, apiKey: string): Promise<ReminderItem[]> {
  return apiJson<ReminderItem[]>(serverUrl, apiKey, "/api/v1/reminders");
}

export function deleteReminder(serverUrl: string, apiKey: string, id: number): Promise<unknown> {
  return deleteResource(serverUrl, apiKey, "reminders", id);
}

export function toggleReminder(
  serverUrl: string,
  apiKey: string,
  id: number,
  done: boolean
): Promise<unknown> {
  return apiJson(serverUrl, apiKey, `/api/v1/reminders/${id}`, {
    method: "PATCH",
    body: JSON.stringify({ done }),
  });
}

export function fetchExpenses(serverUrl: string, apiKey: string): Promise<ExpenseItem[]> {
  return apiJson<ExpenseItem[]>(serverUrl, apiKey, "/api/v1/expenses");
}

export function createExpense(
  serverUrl: string,
  apiKey: string,
  amount: number,
  description: string,
  category = "General"
): Promise<ExpenseItem> {
  return apiJson<ExpenseItem>(serverUrl, apiKey, "/api/v1/expenses", {
    method: "POST",
    body: JSON.stringify({ amount, description, category }),
  });
}

export function deleteExpense(serverUrl: string, apiKey: string, id: number): Promise<unknown> {
  return deleteResource(serverUrl, apiKey, "expenses", id);
}

export function fetchContacts(serverUrl: string, apiKey: string): Promise<ContactItem[]> {
  return apiJson<ContactItem[]>(serverUrl, apiKey, "/api/v1/contacts");
}

export function upsertContact(
  serverUrl: string,
  apiKey: string,
  name: string,
  phone: string
): Promise<ContactItem> {
  return apiJson<ContactItem>(serverUrl, apiKey, "/api/v1/contacts", {
    method: "POST",
    body: JSON.stringify({ name, phone }),
  });
}

export function deleteContact(serverUrl: string, apiKey: string, id: number): Promise<unknown> {
  return deleteResource(serverUrl, apiKey, "contacts", id);
}

export function fetchCreations(
  serverUrl: string,
  apiKey: string,
  kind?: string
): Promise<CreationItem[]> {
  const qs = kind && kind !== "all" ? `?kind=${encodeURIComponent(kind)}` : "";
  return apiJson<CreationItem[]>(serverUrl, apiKey, `/api/v1/creations${qs}`);
}

export function deleteCreation(serverUrl: string, apiKey: string, id: number): Promise<unknown> {
  return deleteResource(serverUrl, apiKey, "creations", id);
}

export function fetchServerLogs(serverUrl: string, apiKey: string): Promise<LogEntry[]> {
  return apiJson<LogEntry[]>(serverUrl, apiKey, "/api/v1/logs");
}

export function fetchAuditLogs(
  serverUrl: string,
  apiKey: string,
  category: AuditCategory = "all",
  limit = 100
): Promise<AuditResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (category && category !== "all") {
    params.set("category", category);
  }
  return apiJson<AuditResponse>(serverUrl, apiKey, `/api/v1/audit?${params.toString()}`);
}

export function clearSessionMemory(
  serverUrl: string,
  apiKey: string,
  sessionId: string
): Promise<unknown> {
  return apiJson(
    serverUrl,
    apiKey,
    `/api/v1/memory/${encodeURIComponent(sessionId)}`,
    { method: "DELETE" }
  );
}

export function fetchLlmSettings(
  serverUrl: string,
  apiKey: string,
  signal?: AbortSignal
): Promise<LlmSettings> {
  return apiJson<LlmSettings>(
    serverUrl,
    apiKey,
    "/api/v1/settings/llm",
    signal ? { signal } : undefined
  );
}

export function updateLlmSettings(
  serverUrl: string,
  apiKey: string,
  payload: LlmSettingsUpdate
): Promise<LlmSettings> {
  return apiJson<LlmSettings>(
    serverUrl,
    apiKey,
    "/api/v1/settings/llm",
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
}
