import * as Notifications from "expo-notifications";
import { Platform } from "react-native";

Notifications.setNotificationHandler({
  handleNotification: async () => ({
    shouldShowAlert: true,
    shouldPlaySound: true,
    shouldSetBadge: false,
  }),
});

let channelConfigured = false;

export async function ensureNotificationPermission(): Promise<boolean> {
  if (Platform.OS === "android" && !channelConfigured) {
    await Notifications.setNotificationChannelAsync("default", {
      name: "Reminders & Timers",
      importance: Notifications.AndroidImportance.HIGH,
      sound: "default",
      vibrationPattern: [0, 250, 250, 250],
    });
    channelConfigured = true;
  }

  const current = await Notifications.getPermissionsAsync();
  if (current.granted) {
    return true;
  }
  const requested = await Notifications.requestPermissionsAsync();
  return requested.granted;
}

export async function scheduleReminderNotification(
  title: string,
  dueAtIso?: string
): Promise<string | null> {
  const granted = await ensureNotificationPermission();
  if (!granted) {
    return null;
  }

  const parsedMs = dueAtIso ? Date.parse(dueAtIso) : Number.NaN;
  const triggerDate =
    Number.isFinite(parsedMs) && parsedMs > Date.now()
      ? new Date(parsedMs)
      : new Date(Date.now() + 2000);

  return Notifications.scheduleNotificationAsync({
    content: {
      title: "Reminder",
      body: title,
      sound: "default",
    },
    trigger: {
      type: Notifications.SchedulableTriggerInputTypes.DATE,
      date: triggerDate,
      channelId: Platform.OS === "android" ? "default" : undefined,
    },
  });
}

export async function scheduleTimerNotification(
  label: string,
  seconds: number
): Promise<string | null> {
  const granted = await ensureNotificationPermission();
  if (!granted) {
    return null;
  }

  return Notifications.scheduleNotificationAsync({
    content: {
      title: "Timer Done",
      body: `${label} finished!`,
      sound: "default",
    },
    trigger: {
      type: Notifications.SchedulableTriggerInputTypes.TIME_INTERVAL,
      seconds: Math.max(1, Math.round(seconds)),
      channelId: Platform.OS === "android" ? "default" : undefined,
    },
  });
}

export async function cancelScheduledNotification(id: string | null | undefined): Promise<void> {
  if (!id) return;
  try {
    await Notifications.cancelScheduledNotificationAsync(id);
  } catch {
    // Ignore if already fired or dismissed
  }
}
