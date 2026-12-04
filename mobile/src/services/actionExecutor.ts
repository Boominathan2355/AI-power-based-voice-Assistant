import { Audio } from "expo-av";
import { Alert, Linking } from "react-native";
import type { AssistantAction } from "../types";

let activeMusicSound: Audio.Sound | null = null;

async function stopActiveMusic(): Promise<void> {
  if (activeMusicSound) {
    try {
      await activeMusicSound.stopAsync();
      await activeMusicSound.unloadAsync();
    } catch {
      // Ignore cleanup errors
    }
    activeMusicSound = null;
  }
}

async function playMusicAction(
  action: AssistantAction,
  serverUrl: string,
  apiKey: string
): Promise<void> {
  if (action.provider === "server" && action.stream_path) {
    await stopActiveMusic();
    let base = serverUrl.trim();
    while (base.endsWith("/")) {
      base = base.slice(0, -1);
    }
    const headers: Record<string, string> = {};
    if (apiKey.trim()) {
      headers["X-API-Key"] = apiKey.trim();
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

export async function executeDeviceAction(
  action: AssistantAction | null,
  options?: {
    serverUrl?: string;
    apiKey?: string;
    onSetTimer?: (seconds: number, label: string) => void;
  }
): Promise<void> {
  if (!action) {
    return;
  }

  if (action.type === "call" && action.phone) {
    const url = `tel:${action.phone}`;
    if (await Linking.canOpenURL(url)) {
      await Linking.openURL(url);
    } else {
      Alert.alert("Call", `Dial ${action.phone}`);
    }
    return;
  }

  if (action.type === "whatsapp" && action.phone) {
    const cleanPhone = action.phone.replaceAll(/[^\d]/g, "");
    const text = encodeURIComponent(action.text || "");
    await Linking.openURL(`https://wa.me/${cleanPhone}?text=${text}`);
    return;
  }

  if (action.type === "sms" && action.phone) {
    const body = encodeURIComponent(action.text || "");
    await Linking.openURL(`sms:${action.phone}?body=${body}`);
    return;
  }

  if (action.type === "play_music") {
    await playMusicAction(
      action,
      options?.serverUrl || "",
      options?.apiKey || ""
    );
    return;
  }

  if (action.type === "set_timer" && action.seconds) {
    options?.onSetTimer?.(action.seconds, action.label || "Timer");
    return;
  }

  if (action.type === "navigate" && action.destination) {
    const q = encodeURIComponent(action.destination);
    await Linking.openURL(`https://www.google.com/maps/search/?api=1&query=${q}`);
    return;
  }

  if (action.type === "schedule_reminder" && action.title) {
    const dueLabel = action.due_at ? new Date(action.due_at).toLocaleTimeString() : "soon";
    Alert.alert("Reminder Saved", `${action.title} (${dueLabel})`);
  }
}

export async function executeDeviceActions(
  actions: AssistantAction[],
  options?: {
    serverUrl?: string;
    apiKey?: string;
    onSetTimer?: (seconds: number, label: string) => void;
  }
): Promise<void> {
  for (const act of actions) {
    await executeDeviceAction(act, options);
  }
}
