import type {
  ContactItem,
  CreationItem,
  ExpenseItem,
  HealthResponse,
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
  const timer = setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch(`${baseUrl}${path}`, {
      ...init,
      headers,
      signal: controller.signal,
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(detail ? `HTTP ${response.status}: ${detail}` : `HTTP ${response.status}`);
    }
    return (await response.json()) as T;
  } finally {
    clearTimeout(timer);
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
      throw new Error(`Health check failed (HTTP ${response.status})`);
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

  try {
    const response = await fetch(
      `${baseUrl}/api/v1/turn?include_audio=true&session_id=${session}&language_mode=${langMode}`,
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
      throw new Error(
        detail ? `Server error (${response.status}): ${detail}` : `HTTP ${response.status}`
      );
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
}): Promise<TurnResponse> {
  return apiJson<TurnResponse>(params.serverUrl, params.apiKey, "/api/v1/chat", {
    method: "POST",
    body: JSON.stringify({
      text: params.text,
      include_audio: true,
      session_id: params.sessionId || "mobile-default",
      language_mode: params.languageMode || "auto",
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
