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
  allowed_languages?: string[];
  asr_loaded: boolean;
  tts_loaded: boolean;
  llm_provider?: string;
}

export type VoiceGender = "male" | "female";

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
