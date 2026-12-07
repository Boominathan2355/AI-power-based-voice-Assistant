import { Audio } from "expo-av";
import { Alert, Linking } from "react-native";
import type { AssistantAction } from "../types";
import { scheduleReminderNotification } from "./notificationService";

export interface ActionExecutionOptions {
  serverUrl?: string;
  apiKey?: string;
  onSetTimer?: (seconds: number, label: string) => void;
}

let activeMusicSound: Audio.Sound | null = null;

async function stopActiveMusic(): Promise<void> {
  if (!activeMusicSound) return;
  try {
    await activeMusicSound.stopAsync();
    await activeMusicSound.unloadAsync();
  } catch {
    // Ignore cleanup errors
  }
  activeMusicSound = null;
}

function stripTrailingSlashes(url: string): string {
  let base = url.trim();
  while (base.endsWith("/")) {
    base = base.slice(0, -1);
  }
  return base;
}

async function playMusicAction(
  action: AssistantAction,
  options?: ActionExecutionOptions
): Promise<void> {
  if (action.provider === "server" && action.stream_path) {
    await stopActiveMusic();
    const base = stripTrailingSlashes(options?.serverUrl || "");
    const headers: Record<string, string> = {};
    const apiKey = (options?.apiKey || "").trim();
    if (apiKey) {
      headers["X-API-Key"] = apiKey;
    }
    const { sound } = await Audio.Sound.createAsync(
      { uri: `${base}${action.stream_path}`, headers },
      { shouldPlay: true }
    );
    activeMusicSound = sound;
    return;
  }

  const encoded = encodeURIComponent(action.query || "music");
  if (action.provider === "spotify") {
    await Linking.openURL(`https://open.spotify.com/search/${encoded}`);
    return;
  }
  if (action.provider === "youtube") {
    await Linking.openURL(`https://www.youtube.com/results?search_query=${encoded}`);
    return;
  }
  await Linking.openURL(`https://music.youtube.com/search?q=${encoded}`);
}

async function handleCallAction(action: AssistantAction): Promise<void> {
  if (!action.phone) return;
  const url = `tel:${action.phone}`;
  if (await Linking.canOpenURL(url)) {
    await Linking.openURL(url);
  } else {
    Alert.alert("Call", `Dial ${action.phone}`);
  }
}

async function handleWhatsAppAction(action: AssistantAction): Promise<void> {
  if (!action.phone) return;
  const cleanPhone = action.phone.replaceAll(/[^\d]/g, "");
  const text = encodeURIComponent(action.text || "");
  await Linking.openURL(`https://wa.me/${cleanPhone}?text=${text}`);
}

async function handleSmsAction(action: AssistantAction): Promise<void> {
  if (!action.phone) return;
  const body = encodeURIComponent(action.text || "");
  await Linking.openURL(`sms:${action.phone}?body=${body}`);
}

async function handleNavigateAction(action: AssistantAction): Promise<void> {
  if (!action.destination) return;
  const query = encodeURIComponent(action.destination);
  await Linking.openURL(`https://www.google.com/maps/search/?api=1&query=${query}`);
}

async function handleReminderAlert(action: AssistantAction): Promise<void> {
  if (!action.title) return;
  await scheduleReminderNotification(action.title, action.due_at);
  const dueLabel = action.due_at ? new Date(action.due_at).toLocaleTimeString() : "soon";
  Alert.alert("Reminder Scheduled", `${action.title} (${dueLabel})`);
}

export async function executeDeviceAction(
  action: AssistantAction | null,
  options?: ActionExecutionOptions
): Promise<void> {
  if (!action) return;

  const asyncHandlers: Record<string, () => Promise<void>> = {
    call: () => handleCallAction(action),
    whatsapp: () => handleWhatsAppAction(action),
    sms: () => handleSmsAction(action),
    play_music: () => playMusicAction(action, options),
    navigate: () => handleNavigateAction(action),
    schedule_reminder: () => handleReminderAlert(action),
  };

  const handler = asyncHandlers[action.type];
  if (handler) {
    await handler();
    return;
  }

  if (action.type === "set_timer" && action.seconds) {
    options?.onSetTimer?.(action.seconds, action.label || "Timer");
  }
}

export async function executeDeviceActions(
  actions: AssistantAction[],
  options?: ActionExecutionOptions
): Promise<void> {
  for (const act of actions) {
    try {
      await executeDeviceAction(act, options);
    } catch {
      // Isolate individual action failures so subsequent actions and UI refresh still run
    }
  }
}
