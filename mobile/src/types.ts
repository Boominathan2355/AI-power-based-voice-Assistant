export interface AssistantAction {
  type: string;
  target?: string;
  phone?: string;
  text?: string;
  id?: number;
  title?: string;
  due_at?: string;
  provider?: string;
  query?: string;
  stream_path?: string;
  seconds?: number;
  label?: string;
  destination?: string;
}

export interface TurnResponse {
  transcript: string;
  language: string;
  command: string;
  reply: string;
  action: AssistantAction | null;
  actions?: AssistantAction[];
  audio_base64: string | null;
  audio_chunks?: string[];
}

export type LanguageMode = "auto" | "english" | "tamil" | "thanglish";

export const ALLOWED_LANGUAGE_MODES: readonly LanguageMode[] = [
  "auto",
  "english",
  "tamil",
  "thanglish",
];

export interface HealthResponse {
  status: string;
  assistant_name?: string;
  allowed_languages?: LanguageMode[];
  supports_tamil?: boolean;
  supports_thanglish?: boolean;
  llm_model?: string;
  language_note?: string;
  asr_loaded: boolean;
  tts_loaded: boolean;
  llm_provider?: string;
}

export type VoiceGender = "male" | "female";

export type LlmProvider = "none" | "ollama" | "gemini" | "openai" | "claude";

export interface LlmSettings {
  llm_provider: LlmProvider;
  llm_model: string;
  has_llm_api_key: boolean;
  llm_base_url: string;
  llm_timeout_s: number;
  llm_max_tokens: number;
  llm_memory_turns: number;
  supported_languages?: LanguageMode[];
  supports_english?: boolean;
  supports_tamil?: boolean;
  supports_thanglish?: boolean;
  language_note?: string;
}

export interface LlmSettingsUpdate {
  llm_provider: LlmProvider;
  llm_model: string;
  llm_api_key?: string | null;
  clear_llm_api_key?: boolean;
  llm_base_url: string;
  llm_timeout_s: number;
  llm_max_tokens: number;
  llm_memory_turns: number;
}

export interface ServerSettings {
  assistantName: string;
  serverUrl: string;
  apiKey: string;
  languageMode: LanguageMode;
  voiceGender: VoiceGender;
}

export interface ConversationEntry {
  id: string;
  transcript: string;
  command: string;
  reply: string;
  action: AssistantAction | null;
  audioBase64: string | null;
  audioChunks?: string[];
  createdAt: string;
}

export interface TodoItem {
  id: number;
  title: string;
  done: boolean;
  created_at: string;
}

export interface ReminderItem {
  id: number;
  title: string;
  due_at: string;
  done: boolean;
  created_at: string;
}

export interface ContactItem {
  id: number;
  name: string;
  phone: string;
}

export interface ExpenseItem {
  id: number;
  amount: number;
  category: string;
  description: string;
  created_at: string;
}

export interface CreationItem {
  id: number;
  kind: string;
  title: string;
  content: string;
  created_at: string;
}

export interface LogEntry {
  id?: string;
  time: string;
  level: string;
  event: string;
  detail: string;
}

export type AuditCategory = "all" | "turn" | "action" | "organizer" | "settings" | "auth" | "error";

export interface AuditLogItem {
  id: number;
  category: string;
  event: string;
  status: "ok" | "warn" | "error";
  detail: string;
  created_at: string;
}

export interface AuditSummary {
  total: number;
  ok: number;
  warn: number;
  error: number;
  by_category: Record<string, number>;
}

export interface AuditResponse {
  items: AuditLogItem[];
  summary: AuditSummary;
}
