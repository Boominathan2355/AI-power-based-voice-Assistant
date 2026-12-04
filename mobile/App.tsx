import { StatusBar } from "expo-status-bar";
import { Audio } from "expo-av";
import React, { useEffect, useRef, useState } from "react";
import {
  Alert,
  AppState,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  SafeAreaView,
  Text,
  View,
} from "react-native";

import {
  ContactsTab,
  ExpensesTab,
  LogsTab,
  RemindersTab,
  StudioTab,
  TodosTab,
} from "./src/components/OrganizerTabs";
import { SettingsModal } from "./src/components/SettingsModal";
import { VoiceState, VoiceTab } from "./src/components/VoiceTab";
import { executeDeviceActions } from "./src/services/actionExecutor";
import {
  checkHealth,
  clearSessionMemory,
  createExpense,
  createTodo,
  deleteContact,
  deleteCreation,
  deleteExpense,
  deleteReminder,
  deleteTodo,
  fetchContacts,
  fetchCreations,
  fetchExpenses,
  fetchReminders,
  fetchServerLogs,
  fetchTodos,
  sendTextTurn,
  sendVoiceTurn,
  toggleReminder,
  toggleTodo,
  upsertContact,
} from "./src/services/assistantApi";
import {
  playBase64Wav,
  readRecordingChunk,
  requestMicPermission,
  startRecording,
  stopRecording,
} from "./src/services/audioService";
import {
  cancelScheduledNotification,
  ensureNotificationPermission,
  scheduleTimerNotification,
} from "./src/services/notificationService";
import {
  openWsStreamingSession,
  sendTurnViaWebSocket,
  type WsStreamingSession,
} from "./src/services/wsVoiceClient";
import {
  DEFAULT_ASSISTANT_NAME,
  DEFAULT_SERVER_PLACEHOLDER,
  DEFAULT_SETTINGS,
  loadSettings,
  saveSettings,
} from "./src/storage/settingsStorage";
import { styles } from "./src/styles";
import {
  ALLOWED_LANGUAGE_MODES,
  type ContactItem,
  type ConversationEntry,
  type CreationItem,
  type ExpenseItem,
  type LanguageMode,
  type LogEntry,
  type ReminderItem,
  type ServerSettings,
  type TodoItem,
} from "./src/types";

type TabName = "voice" | "tasks" | "expenses" | "studio" | "more";
const SESSION_ID = "mobile-default";
const MAX_APP_LOGS = 120;
const TABS: { key: TabName; label: string; icon: string }[] = [
  { key: "voice", label: "Voice", icon: "🎙" },
  { key: "tasks", label: "Tasks", icon: "✓" },
  { key: "expenses", label: "Spend", icon: "₹" },
  { key: "studio", label: "Studio", icon: "✦" },
  { key: "more", label: "More", icon: "☰" },
];
const HEALTH_CHECK_INTERVAL_MS = 25 * 60 * 1000;

function getStatusLabel(connected: boolean | null): string {
  if (connected === true) return "Online";
  if (connected === false) return "Offline";
  return "Unchecked";
}

function getStatusPillStyle(connected: boolean | null) {
  if (connected === true) return styles.statusOk;
  if (connected === false) return styles.statusErr;
  return styles.statusUnknown;
}

function isConfiguredServerUrl(url: string): boolean {
  const trimmed = url.trim();
  return Boolean(trimmed) && trimmed !== DEFAULT_SERVER_PLACEHOLDER;
}

function resolveActionsList(result: {
  action: ConversationEntry["action"];
  actions?: ConversationEntry["action"][];
}): NonNullable<ConversationEntry["action"]>[] {
  if (result.actions && result.actions.length > 0) {
    return result.actions.filter((item): item is NonNullable<typeof item> => item !== null);
  }
  return result.action ? [result.action] : [];
}

function TimerBanner(props: Readonly<{ label: string; remaining: number; onCancel: () => void }>) {
  const mins = Math.floor(props.remaining / 60);
  const secs = String(props.remaining % 60).padStart(2, "0");
  return (
    <View style={styles.timerBanner}>
      <Text style={styles.timerText}>
        {props.label}: {mins}:{secs}
      </Text>
      <Pressable onPress={props.onCancel}>
        <Text style={styles.deleteText}>Cancel</Text>
      </Pressable>
    </View>
  );
}

export default function App() {
  const [tab, setTab] = useState<TabName>("voice");
  const [settings, setSettings] = useState<ServerSettings>(DEFAULT_SETTINGS);
  const [draftName, setDraftName] = useState(DEFAULT_SETTINGS.assistantName);
  const [draftUrl, setDraftUrl] = useState(DEFAULT_SETTINGS.serverUrl);
  const [draftKey, setDraftKey] = useState(DEFAULT_SETTINGS.apiKey);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [savingSettings, setSavingSettings] = useState(false);
  const [clearingMemory, setClearingMemory] = useState(false);
  const [modalError, setModalError] = useState<string | null>(null);
  const [organizerBusy, setOrganizerBusy] = useState(false);

  const [connected, setConnected] = useState<boolean | null>(null);
  const [allowedLanguages, setAllowedLanguages] = useState<readonly LanguageMode[]>(
    ALLOWED_LANGUAGE_MODES
  );
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [liveMode, setLiveMode] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [liveTranscript, setLiveTranscript] = useState<string | null>(null);
  const [liveReply, setLiveReply] = useState<string | null>(null);
  const [speakingText, setSpeakingText] = useState<string | null>(null);
  const [feedbackMsg, setFeedbackMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [history, setHistory] = useState<ConversationEntry[]>([]);

  const [todos, setTodos] = useState<TodoItem[]>([]);
  const [newTodo, setNewTodo] = useState("");
  const [reminders, setReminders] = useState<ReminderItem[]>([]);
  const [expenses, setExpenses] = useState<ExpenseItem[]>([]);
  const [expenseAmount, setExpenseAmount] = useState("");
  const [expenseDesc, setExpenseDesc] = useState("");
  const [creations, setCreations] = useState<CreationItem[]>([]);
  const [studioFilter, setStudioFilter] = useState<"all" | "story" | "song" | "idea">("all");
  const [contacts, setContacts] = useState<ContactItem[]>([]);
  const [contactName, setContactName] = useState("");
  const [contactPhone, setContactPhone] = useState("");
  const [tasksSubTab, setTasksSubTab] = useState<"todos" | "reminders">("todos");
  const [moreSubTab, setMoreSubTab] = useState<"logs" | "contacts">("logs");
  const [logSource, setLogSource] = useState<"app" | "server">("app");
  const [appLogs, setAppLogs] = useState<LogEntry[]>([]);
  const [serverLogs, setServerLogs] = useState<LogEntry[]>([]);
  const [loadingLogs, setLoadingLogs] = useState(false);
  const [activeTimer, setActiveTimer] = useState<{
    remaining: number;
    label: string;
    notificationId?: string | null;
  } | null>(null);

  const recordingRef = useRef<Audio.Recording | null>(null);
  const micStartingRef = useRef(false);
  const feedbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const wsSessionRef = useRef<WsStreamingSession | null>(null);
  const streamTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const streamOffsetRef = useRef<number>(0);
  const liveModeRef = useRef(false);
  const speechDetectedRef = useRef(false);
  const silenceSinceRef = useRef<number | null>(null);
  const autoStoppingRef = useRef(false);
  const lastHealthCheckRef = useRef<number>(0);
  const hasActiveTimer = activeTimer !== null;

  useEffect(() => {
    liveModeRef.current = liveMode;
  }, [liveMode]);

  useEffect(() => {
    void ensureNotificationPermission();
    void (async () => {
      const saved = await loadSettings();
      setSettings(saved);
      setDraftName(saved.assistantName);
      setDraftUrl(saved.serverUrl);
      setDraftKey(saved.apiKey);
      if (isConfiguredServerUrl(saved.serverUrl)) {
        const ok = await refreshHealth(saved.serverUrl);
        if (ok) {
          await refreshOrganizerData(saved.serverUrl, saved.apiKey);
        }
      }
    })();
  }, []);

  useEffect(() => {
    if (!isConfiguredServerUrl(settings.serverUrl)) {
      return;
    }
    const runDueCheck = () => {
      if (Date.now() - lastHealthCheckRef.current >= HEALTH_CHECK_INTERVAL_MS) {
        void refreshHealth(settings.serverUrl);
      }
    };
    const intervalId = setInterval(() => {
      void refreshHealth(settings.serverUrl);
    }, HEALTH_CHECK_INTERVAL_MS);
    const sub = AppState.addEventListener("change", (nextState) => {
      if (nextState === "active") {
        runDueCheck();
      }
    });
    return () => {
      clearInterval(intervalId);
      sub.remove();
    };
  }, [settings.serverUrl]);

  useEffect(() => {
    if (!hasActiveTimer) return;
    const id = setInterval(() => {
      setActiveTimer((prev) => {
        if (!prev) return null;
        if (prev.remaining <= 1) {
          Alert.alert("Timer Done", `${prev.label} finished!`);
          return null;
        }
        return { ...prev, remaining: prev.remaining - 1 };
      });
    }, 1000);
    return () => clearInterval(id);
  }, [hasActiveTimer]);

  function addAppLog(level: "info" | "warn" | "error", event: string, detail: string): void {
    const entry: LogEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      time: new Date().toLocaleTimeString(),
      level,
      event,
      detail,
    };
    setAppLogs((prev) => [entry, ...prev].slice(0, MAX_APP_LOGS));
  }

  function showFeedback(message: string): void {
    setErrorMsg(null);
    setFeedbackMsg(message);
    if (feedbackTimerRef.current) {
      clearTimeout(feedbackTimerRef.current);
    }
    feedbackTimerRef.current = setTimeout(() => {
      setFeedbackMsg(null);
    }, 2800);
  }

  async function refreshHealth(url: string): Promise<boolean> {
    lastHealthCheckRef.current = Date.now();
    try {
      const health = await checkHealth(url);
      if (Array.isArray(health.allowed_languages)) {
        const filtered = ALLOWED_LANGUAGE_MODES.filter((mode) =>
          health.allowed_languages?.includes(mode)
        );
        if (filtered.length > 0) {
          setAllowedLanguages(filtered);
        }
      }
      setConnected(true);
      setErrorMsg(null);
      addAppLog("info", "health_ok", `${url} (${health.assistant_name ?? "ready"})`);
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Could not reach server /health";
      setConnected(false);
      setErrorMsg(msg);
      addAppLog("error", "health_error", `${url}: ${msg}`);
      return false;
    }
  }

  async function refreshServerLogs(url: string, key: string): Promise<void> {
    setLoadingLogs(true);
    try {
      const logs = await fetchServerLogs(url, key);
      setServerLogs(logs);
      addAppLog("info", "server_logs_fetched", `${logs.length} entries`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to fetch server logs";
      addAppLog("error", "server_logs_error", msg);
      setErrorMsg(msg);
    } finally {
      setLoadingLogs(false);
    }
  }

  async function refreshOrganizerData(url: string, key: string): Promise<void> {
    try {
      const [t, r, e, cr, c] = await Promise.all([
        fetchTodos(url, key),
        fetchReminders(url, key),
        fetchExpenses(url, key),
        fetchCreations(url, key),
        fetchContacts(url, key),
      ]);
      setTodos(t);
      setReminders(r);
      setExpenses(e);
      setCreations(cr);
      setContacts(c);
    } catch {
      // Ignore until server URL/key is configured
    }
  }

  async function handleSaveSettings(): Promise<void> {
    setSavingSettings(true);
    setModalError(null);
    try {
      const next: ServerSettings = {
        assistantName: draftName.trim() || DEFAULT_ASSISTANT_NAME,
        serverUrl: draftUrl.trim() || DEFAULT_SETTINGS.serverUrl,
        apiKey: draftKey.trim(),
        languageMode: settings.languageMode,
      };
      await saveSettings(next);
      setSettings(next);
      const ok = await refreshHealth(next.serverUrl);
      if (ok) {
        await refreshOrganizerData(next.serverUrl, next.apiKey);
        setSettingsOpen(false);
        showFeedback("Settings saved & connected!");
      } else {
        setModalError("Saved, but server is unreachable (HTTP 502 / offline). Start assistant-api on InstaBox.");
      }
    } finally {
      setSavingSettings(false);
    }
  }

  async function handleClearMemory(): Promise<void> {
    setClearingMemory(true);
    setModalError(null);
    try {
      await clearSessionMemory(settings.serverUrl, settings.apiKey, SESSION_ID);
      setHistory([]);
      showFeedback("Conversation memory cleared");
      Alert.alert("Memory Cleared", "Conversation history has been reset.");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to clear memory";
      setModalError(msg);
      setErrorMsg(msg);
    } finally {
      setClearingMemory(false);
    }
  }

  async function applyTurnResult(result: Awaited<ReturnType<typeof sendVoiceTurn>>): Promise<void> {
    setConnected(true);
    const entry: ConversationEntry = {
      id: `${Date.now()}`,
      transcript: result.transcript || "(silence)",
      command: result.command,
      reply: result.reply,
      action: result.action,
      audioBase64: result.audio_base64,
      createdAt: new Date().toLocaleTimeString(),
    };
    setHistory((prev) => [entry, ...prev]);
    addAppLog(
      "info",
      "turn_result",
      `You: "${entry.transcript}" -> Reply: "${result.reply.slice(0, 90)}"`
    );

    if (result.audio_base64) {
      setVoiceState("speaking");
      setSpeakingText(result.reply);
      try {
        await playBase64Wav(result.audio_base64);
      } finally {
        setSpeakingText(null);
      }
    }

    const actionsList = resolveActionsList(result);
    if (actionsList.length > 0) {
      await executeDeviceActions(actionsList, {
        serverUrl: settings.serverUrl,
        apiKey: settings.apiKey,
        onSetTimer: (seconds, label) => {
          void scheduleTimerNotification(label, seconds).then((notificationId) => {
            setActiveTimer({ remaining: seconds, label, notificationId });
          });
        },
      });
      await refreshOrganizerData(settings.serverUrl, settings.apiKey);
    }
  }

  function stopChunkStreaming(): void {
    if (streamTimerRef.current) {
      clearInterval(streamTimerRef.current);
      streamTimerRef.current = null;
    }
  }

  function startAndroidChunkStreaming(recording: Audio.Recording): void {
    if (Platform.OS !== "android") return;
    const recUri = recording.getURI();
    if (!recUri) return;

    streamOffsetRef.current = 0;
    wsSessionRef.current?.abort();
    wsSessionRef.current = openWsStreamingSession(
      {
        serverUrl: settings.serverUrl,
        apiKey: settings.apiKey,
        filename: "stream.aac",
        sessionId: SESSION_ID,
        languageMode: settings.languageMode,
      },
      {
        onPartialTranscript: (text) => {
          if (text) setLiveTranscript(text);
        },
        onTranscript: (text) => setLiveTranscript(text || "(silence)"),
        onReply: ({ reply }) => setLiveReply(reply),
      }
    );

    let reading = false;
    streamTimerRef.current = setInterval(() => {
      if (reading || !wsSessionRef.current) return;
      reading = true;
      void readRecordingChunk(recUri, streamOffsetRef.current)
        .then((chunk) => {
          if (!chunk) return;
          streamOffsetRef.current = chunk.nextOffset;
          wsSessionRef.current?.sendChunk(chunk.base64);
        })
        .catch(() => undefined)
        .finally(() => {
          reading = false;
        });
    }, 900);
  }

  async function beginListening(): Promise<void> {
    if (micStartingRef.current) return;
    if (!isConfiguredServerUrl(settings.serverUrl)) {
      setSettingsOpen(true);
      return;
    }
    micStartingRef.current = true;
    try {
      const granted = await requestMicPermission();
      if (!granted) {
        setErrorMsg("Microphone permission is required to record voice.");
        setLiveMode(false);
        return;
      }
      speechDetectedRef.current = false;
      silenceSinceRef.current = null;
      autoStoppingRef.current = false;
      setAudioLevel(0);
      setLiveTranscript(null);
      setLiveReply(null);
      stopChunkStreaming();

      if (recordingRef.current) {
        try {
          await stopRecording(recordingRef.current);
        } catch {
          // Ignore cleanup of stale recording
        }
        recordingRef.current = null;
      }

      const started = await startRecording((level01, db) => {
        setAudioLevel(level01);
        if (!liveModeRef.current || autoStoppingRef.current) return;

        if (db > -38) {
          speechDetectedRef.current = true;
          silenceSinceRef.current = null;
        } else if (speechDetectedRef.current) {
          silenceSinceRef.current ??= Date.now();
          if (Date.now() - silenceSinceRef.current >= 1200) {
            autoStoppingRef.current = true;
            const active = recordingRef.current;
            recordingRef.current = null;
            if (active) {
              void submitRecordedTurn(active);
            }
          }
        }
      });
      recordingRef.current = started.recording;
      if (started.isStreamableAac) {
        startAndroidChunkStreaming(started.recording);
      }
      setVoiceState("recording");
      addAppLog("info", "mic_started", started.isStreamableAac ? "AAC stream mode" : "Standard mode");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to start recording";
      stopChunkStreaming();
      wsSessionRef.current?.abort();
      wsSessionRef.current = null;
      setVoiceState("idle");
      setErrorMsg(msg);
      addAppLog("error", "mic_start_error", msg);
      Alert.alert("Microphone Error", msg);
    } finally {
      micStartingRef.current = false;
    }
  }

  async function submitRecordedTurn(activeRecording: Audio.Recording): Promise<void> {
    stopChunkStreaming();
    setAudioLevel(0);
    setVoiceState("processing");
    let openedExternalApp = false;
    const activeStream = wsSessionRef.current;
    wsSessionRef.current = null;

    try {
      const audioUri = await stopRecording(activeRecording);
      let result;
      try {
        if (activeStream) {
          const tail = await readRecordingChunk(audioUri, streamOffsetRef.current).catch(() => null);
          if (tail) {
            streamOffsetRef.current = tail.nextOffset;
            activeStream.sendChunk(tail.base64);
          }
          result = await activeStream.finish();
          addAppLog("info", "voice_ws_stream_ok", "Mid-speech WebSocket stream completed");
        } else {
          result = await sendTurnViaWebSocket(
            {
              serverUrl: settings.serverUrl,
              apiKey: settings.apiKey,
              audioUri,
              sessionId: SESSION_ID,
              languageMode: settings.languageMode,
            },
            {
              onTranscript: (text) => setLiveTranscript(text || "(silence)"),
              onReply: ({ reply }) => setLiveReply(reply),
            }
          );
          addAppLog("info", "voice_ws_ok", "Turn completed over WebSocket");
        }
      } catch (wsErr) {
        activeStream?.abort();
        const wsMsg = wsErr instanceof Error ? wsErr.message : "WS failed";
        addAppLog("warn", "voice_ws_fallback", `${wsMsg}; falling back to HTTP`);
        result = await sendVoiceTurn({
          serverUrl: settings.serverUrl,
          apiKey: settings.apiKey,
          audioUri,
          sessionId: SESSION_ID,
          languageMode: settings.languageMode,
        });
      }
      setLiveTranscript(null);
      setLiveReply(null);
      const actionsList = resolveActionsList(result);
      openedExternalApp = actionsList.some((a) =>
        ["call", "whatsapp", "sms", "navigate"].includes(a.type)
      );
      await applyTurnResult(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Voice turn failed";
      setLiveTranscript(null);
      setLiveReply(null);
      setErrorMsg(msg);
      addAppLog("error", "voice_turn_error", msg);
    } finally {
      setVoiceState("idle");
      if (liveModeRef.current && !openedExternalApp) {
        void beginListening();
      }
    }
  }

  async function handleToggleLiveMode(): Promise<void> {
    const next = !liveMode;
    setLiveMode(next);
    liveModeRef.current = next;
    if (next && voiceState === "idle") {
      await beginListening();
    } else if (!next && voiceState === "recording") {
      const active = recordingRef.current;
      recordingRef.current = null;
      if (active) {
        await submitRecordedTurn(active);
      }
    }
  }

  async function handleSendText(text: string): Promise<void> {
    if (!isConfiguredServerUrl(settings.serverUrl)) {
      setSettingsOpen(true);
      return;
    }
    setErrorMsg(null);
    setVoiceState("processing");
    try {
      const result = await sendTextTurn({
        serverUrl: settings.serverUrl,
        apiKey: settings.apiKey,
        text,
        sessionId: SESSION_ID,
        languageMode: settings.languageMode,
      });
      await applyTurnResult(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Text turn failed";
      setErrorMsg(msg);
      addAppLog("error", "text_turn_error", msg);
    } finally {
      setVoiceState("idle");
    }
  }

  async function handleMicPress(): Promise<void> {
    if (voiceState === "processing" || voiceState === "speaking") return;
    setErrorMsg(null);

    if (voiceState === "idle") {
      await beginListening();
      return;
    }

    if (liveModeRef.current) {
      setLiveMode(false);
      liveModeRef.current = false;
    }
    const activeRecording = recordingRef.current;
    recordingRef.current = null;
    if (!activeRecording) {
      setVoiceState("idle");
      return;
    }
    await submitRecordedTurn(activeRecording);
  }

  async function handleReplay(audioBase64: string, replyText: string): Promise<void> {
    if (voiceState !== "idle") return;
    setVoiceState("speaking");
    setSpeakingText(replyText);
    try {
      await playBase64Wav(audioBase64);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Audio playback failed");
    } finally {
      setSpeakingText(null);
      setVoiceState("idle");
    }
  }

  async function handleSelectLanguage(mode: LanguageMode): Promise<void> {
    const next: ServerSettings = { ...settings, languageMode: mode };
    setSettings(next);
    await saveSettings(next);
    showFeedback(`Language set to ${mode}`);
  }

  async function runOrganizerAction(
    action: () => Promise<void>,
    errorFallback: string,
    successMessage: string
  ): Promise<void> {
    setOrganizerBusy(true);
    try {
      await action();
      await refreshOrganizerData(settings.serverUrl, settings.apiKey);
      showFeedback(successMessage);
      addAppLog("info", "organizer_ok", successMessage);
    } catch (err) {
      const msg = err instanceof Error ? err.message : errorFallback;
      setErrorMsg(msg);
      addAppLog("error", "organizer_error", msg);
    } finally {
      setOrganizerBusy(false);
    }
  }

  function renderTasksTab() {
    return (
      <View style={styles.tabBody}>
        <View style={styles.subTabRow}>
          {(["todos", "reminders"] as const).map((sub) => {
            const active = tasksSubTab === sub;
            return (
              <Pressable
                key={sub}
                style={[styles.subTabBtn, active && styles.subTabBtnActive]}
                onPress={() => setTasksSubTab(sub)}
              >
                <Text style={[styles.subTabText, active && styles.subTabTextActive]}>
                  {sub === "todos" ? "To-Dos" : "Reminders"}
                </Text>
              </Pressable>
            );
          })}
        </View>
        {tasksSubTab === "todos" ? (
          <TodosTab
            todos={todos}
            newTodo={newTodo}
            busy={organizerBusy}
            onChangeNewTodo={setNewTodo}
            onAdd={() => {
              if (!newTodo.trim()) {
                setErrorMsg("Enter a task first.");
                return;
              }
              void runOrganizerAction(
                async () => {
                  await createTodo(settings.serverUrl, settings.apiKey, newTodo.trim());
                  setNewTodo("");
                },
                "Could not add to-do",
                "Task added"
              );
            }}
            onToggle={(item) =>
              void runOrganizerAction(
                () =>
                  toggleTodo(settings.serverUrl, settings.apiKey, item.id, !item.done).then(
                    () => undefined
                  ),
                "Could not update to-do",
                item.done ? "Task reopened" : "Task completed"
              )
            }
            onDelete={(id) =>
              void runOrganizerAction(
                () => deleteTodo(settings.serverUrl, settings.apiKey, id).then(() => undefined),
                "Could not delete to-do",
                "Task deleted"
              )
            }
          />
        ) : (
          <RemindersTab
            reminders={reminders}
            busy={organizerBusy}
            onToggle={(item) =>
              void runOrganizerAction(
                () =>
                  toggleReminder(settings.serverUrl, settings.apiKey, item.id, !item.done).then(
                    () => undefined
                  ),
                "Could not update reminder",
                item.done ? "Reminder reopened" : "Reminder completed"
              )
            }
            onDelete={(id) =>
              void runOrganizerAction(
                () => deleteReminder(settings.serverUrl, settings.apiKey, id).then(() => undefined),
                "Could not delete reminder",
                "Reminder deleted"
              )
            }
          />
        )}
      </View>
    );
  }

  function renderMoreTab() {
    return (
      <View style={styles.tabBody}>
        <View style={styles.subTabRow}>
          {(["logs", "contacts"] as const).map((sub) => {
            const active = moreSubTab === sub;
            return (
              <Pressable
                key={sub}
                style={[styles.subTabBtn, active && styles.subTabBtnActive]}
                onPress={() => {
                  setMoreSubTab(sub);
                  if (sub === "logs" && logSource === "server" && connected) {
                    void refreshServerLogs(settings.serverUrl, settings.apiKey);
                  }
                }}
              >
                <Text style={[styles.subTabText, active && styles.subTabTextActive]}>
                  {sub === "logs" ? "Logs" : "Contacts"}
                </Text>
              </Pressable>
            );
          })}
        </View>
        {moreSubTab === "logs" ? (
          <LogsTab
            source={logSource}
            appLogs={appLogs}
            serverLogs={serverLogs}
            loading={loadingLogs}
            onChangeSource={(src) => {
              setLogSource(src);
              if (src === "server" && connected) {
                void refreshServerLogs(settings.serverUrl, settings.apiKey);
              }
            }}
            onRefreshServer={() => void refreshServerLogs(settings.serverUrl, settings.apiKey)}
            onClearAppLogs={() => setAppLogs([])}
          />
        ) : (
          <ContactsTab
            contacts={contacts}
            contactName={contactName}
            contactPhone={contactPhone}
            busy={organizerBusy}
            onChangeName={setContactName}
            onChangePhone={setContactPhone}
            onSave={() => {
              if (!contactName.trim() || !contactPhone.trim()) {
                setErrorMsg("Enter both name and phone number.");
                return;
              }
              void runOrganizerAction(
                async () => {
                  await upsertContact(
                    settings.serverUrl,
                    settings.apiKey,
                    contactName.trim(),
                    contactPhone.trim()
                  );
                  setContactName("");
                  setContactPhone("");
                },
                "Could not save contact",
                "Contact saved"
              );
            }}
            onDelete={(id) =>
              void runOrganizerAction(
                () => deleteContact(settings.serverUrl, settings.apiKey, id).then(() => undefined),
                "Could not delete contact",
                "Contact deleted"
              )
            }
          />
        )}
      </View>
    );
  }

  function renderActiveTab() {
    if (tab === "tasks") {
      return renderTasksTab();
    }
    if (tab === "expenses") {
      return (
        <ExpensesTab
          expenses={expenses}
          amount={expenseAmount}
          description={expenseDesc}
          busy={organizerBusy}
          onChangeAmount={setExpenseAmount}
          onChangeDescription={setExpenseDesc}
          onAdd={() => {
            const num = Number.parseFloat(expenseAmount);
            if (!Number.isFinite(num) || num <= 0 || !expenseDesc.trim()) {
              setErrorMsg("Enter a valid amount and item description.");
              return;
            }
            void runOrganizerAction(
              async () => {
                await createExpense(settings.serverUrl, settings.apiKey, num, expenseDesc.trim());
                setExpenseAmount("");
                setExpenseDesc("");
              },
              "Could not add expense",
              "Expense saved"
            );
          }}
          onDelete={(id) =>
            void runOrganizerAction(
              () => deleteExpense(settings.serverUrl, settings.apiKey, id).then(() => undefined),
              "Could not delete expense",
              "Expense deleted"
            )
          }
        />
      );
    }
    if (tab === "studio") {
      return (
        <StudioTab
          creations={creations}
          filter={studioFilter}
          busy={organizerBusy}
          onChangeFilter={setStudioFilter}
          onDelete={(id) =>
            void runOrganizerAction(
              () => deleteCreation(settings.serverUrl, settings.apiKey, id).then(() => undefined),
              "Could not delete item",
              "Creation deleted"
            )
          }
        />
      );
    }
    if (tab === "more") {
      return renderMoreTab();
    }
    return (
      <VoiceTab
        assistantName={settings.assistantName}
        history={history}
        voiceState={voiceState}
        liveMode={liveMode}
        audioLevel={audioLevel}
        liveTranscript={liveTranscript}
        liveReply={liveReply}
        speakingText={speakingText}
        allowedLanguages={allowedLanguages}
        languageMode={settings.languageMode}
        onSelectLanguage={(mode) => void handleSelectLanguage(mode)}
        onToggleLiveMode={() => void handleToggleLiveMode()}
        onMicPress={() => void handleMicPress()}
        onSendText={(txt) => void handleSendText(txt)}
        onReplay={(b64, txt) => void handleReplay(b64, txt)}
      />
    );
  }

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="light" />
      <KeyboardAvoidingView
        style={styles.keyboardAvoid}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
      >
        <View style={styles.header}>
          <View style={styles.headerLeft}>
            <Text style={styles.title} numberOfLines={1}>
              {settings.assistantName}
            </Text>
            <Text style={styles.subtitle} numberOfLines={1} ellipsizeMode="middle">
              {settings.serverUrl}
            </Text>
          </View>
          <View style={styles.headerRight}>
            <View style={[styles.statusPill, getStatusPillStyle(connected)]}>
              <Text style={styles.statusText}>{getStatusLabel(connected)}</Text>
            </View>
            <Pressable style={styles.settingsBtn} onPress={() => setSettingsOpen(true)}>
              <Text style={styles.settingsBtnText}>Settings</Text>
            </Pressable>
          </View>
        </View>

        {errorMsg ? (
          <View style={styles.errorBanner}>
            <Text style={styles.errorText}>{errorMsg}</Text>
          </View>
        ) : null}

        {feedbackMsg ? (
          <View style={styles.feedbackBanner}>
            <Text style={styles.feedbackText}>{feedbackMsg}</Text>
          </View>
        ) : null}

        {activeTimer ? (
          <TimerBanner
            label={activeTimer.label}
            remaining={activeTimer.remaining}
            onCancel={() => {
              void cancelScheduledNotification(activeTimer.notificationId);
              setActiveTimer(null);
            }}
          />
        ) : null}

        {renderActiveTab()}

        <View style={styles.tabBar}>
          {TABS.map(({ key, label, icon }) => {
            const active = tab === key;
            return (
              <Pressable
                key={key}
                style={[styles.tabBtn, active && styles.tabBtnActive]}
                onPress={() => {
                  setTab(key);
                  if (connected) {
                    void refreshOrganizerData(settings.serverUrl, settings.apiKey);
                    if (key === "more" && moreSubTab === "logs" && logSource === "server") {
                      void refreshServerLogs(settings.serverUrl, settings.apiKey);
                    }
                  }
                }}
              >
                <Text style={[styles.tabIcon, active && styles.tabIconActive]}>{icon}</Text>
                <Text numberOfLines={1} style={[styles.tabText, active && styles.tabTextActive]}>
                  {label}
                </Text>
              </Pressable>
            );
          })}
        </View>
      </KeyboardAvoidingView>

      <SettingsModal
        visible={settingsOpen}
        draftName={draftName}
        draftUrl={draftUrl}
        draftKey={draftKey}
        saving={savingSettings}
        clearing={clearingMemory}
        modalError={modalError}
        onChangeName={setDraftName}
        onChangeUrl={setDraftUrl}
        onChangeKey={setDraftKey}
        onClearMemory={() => void handleClearMemory()}
        onCancel={() => {
          setModalError(null);
          setSettingsOpen(false);
        }}
        onSave={() => void handleSaveSettings()}
      />
    </SafeAreaView>
  );
}
