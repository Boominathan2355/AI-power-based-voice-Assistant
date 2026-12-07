import AsyncStorage from "@react-native-async-storage/async-storage";
import {
  ALLOWED_LANGUAGE_MODES,
  type LanguageMode,
  type ServerSettings,
  type VoiceGender,
} from "../types";

const STORAGE_KEY = "voice_assistant_server_settings_v1";

export const DEFAULT_SERVER_PLACEHOLDER = "https://voice.example.com";
export const DEFAULT_ASSISTANT_NAME = "Voice Assistant";

export const DEFAULT_SETTINGS: ServerSettings = {
  assistantName: (process.env.EXPO_PUBLIC_ASSISTANT_NAME || "").trim() || DEFAULT_ASSISTANT_NAME,
  serverUrl: (process.env.EXPO_PUBLIC_SERVER_URL || "").trim() || DEFAULT_SERVER_PLACEHOLDER,
  apiKey: (process.env.EXPO_PUBLIC_API_KEY || "").trim(),
  languageMode: "auto",
  voiceGender: "female",
};

interface StoredSettings extends ServerSettings {
  envServerUrl?: string;
}

function isPlaceholderUrl(url: string): boolean {
  const trimmed = url.trim();
  return !trimmed || trimmed.includes("YOUR_INTABOX_IP") || trimmed === DEFAULT_SERVER_PLACEHOLDER;
}

export async function loadSettings(): Promise<ServerSettings> {
  try {
    const raw = await AsyncStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return DEFAULT_SETTINGS;
    }
    const parsed = JSON.parse(raw) as Partial<StoredSettings>;
    const envChanged =
      !isPlaceholderUrl(DEFAULT_SETTINGS.serverUrl) &&
      parsed.envServerUrl !== DEFAULT_SETTINGS.serverUrl;

    const storedUrl = typeof parsed.serverUrl === "string" ? parsed.serverUrl.trim() : "";
    const serverUrl =
      envChanged || isPlaceholderUrl(storedUrl) ? DEFAULT_SETTINGS.serverUrl : storedUrl;

    const envKey = DEFAULT_SETTINGS.apiKey;
    const storedKey = typeof parsed.apiKey === "string" ? parsed.apiKey : "";
    const apiKey = envChanged && envKey ? envKey : storedKey || envKey;

    const storedName =
      typeof parsed.assistantName === "string" && parsed.assistantName.trim()
        ? parsed.assistantName.trim()
        : DEFAULT_SETTINGS.assistantName;

    const rawLang = parsed.languageMode as LanguageMode | undefined;
    const languageMode: LanguageMode =
      rawLang && ALLOWED_LANGUAGE_MODES.includes(rawLang) ? rawLang : "auto";
    const voiceGender: VoiceGender = parsed.voiceGender === "male" ? "male" : "female";

    return { assistantName: storedName, serverUrl, apiKey, languageMode, voiceGender };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export async function saveSettings(settings: ServerSettings): Promise<void> {
  const payload: StoredSettings = {
    ...settings,
    envServerUrl: DEFAULT_SETTINGS.serverUrl,
  };
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
}
