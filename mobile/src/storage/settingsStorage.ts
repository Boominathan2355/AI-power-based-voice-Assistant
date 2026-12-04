import AsyncStorage from "@react-native-async-storage/async-storage";
import type { ServerSettings } from "../types";

const STORAGE_KEY = "voice_assistant_server_settings_v1";

export const DEFAULT_SERVER_PLACEHOLDER = "https://voice.example.com";

export const DEFAULT_SETTINGS: ServerSettings = {
  serverUrl: (process.env.EXPO_PUBLIC_SERVER_URL || "").trim() || DEFAULT_SERVER_PLACEHOLDER,
  apiKey: (process.env.EXPO_PUBLIC_API_KEY || "").trim(),
};

export async function loadSettings(): Promise<ServerSettings> {
  try {
    const raw = await AsyncStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return DEFAULT_SETTINGS;
    }
    const parsed = JSON.parse(raw) as Partial<ServerSettings>;
    return {
      serverUrl:
        typeof parsed.serverUrl === "string" && parsed.serverUrl.trim()
          ? parsed.serverUrl
          : DEFAULT_SETTINGS.serverUrl,
      apiKey: typeof parsed.apiKey === "string" ? parsed.apiKey : "",
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export async function saveSettings(settings: ServerSettings): Promise<void> {
  await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
}
