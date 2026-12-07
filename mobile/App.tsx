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

import { HudDrawer } from "./src/components/HudDrawer";
import { SettingsModal } from "./src/components/SettingsModal";
import {
  type HudModuleKey,
  type ThinkingStepItem,
  type VoiceState,
  VoiceTab,
} from "./src/components/VoiceTab";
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
  type AudioChunkQueue,
  createAudioChunkQueue,
  playBase64Wav,
  readRecordingChunk,
  requestMicPermission,
  startRecording,
  stopPlayback,
  stopRecording,
} from "./src/services/audioService";
import {
  cancelScheduledNotification,
  ensureNotificationPermission,
  scheduleTimerNotification,
} from "./src/services/notificationService";
import {
  createPersistentWsClient,
  type PersistentWsClient,
  type WsTurnCallbacks,
} from "./src/services/wsVoiceClient";
import {
  DEFAULT_ASSISTANT_NAME,
  DEFAULT_SERVER_PLACEHOLDER,
  DEFAULT_SETTINGS,
  loadSettings,
  saveSettings,
} from "./src/storage/settingsStorage";
import { styles } from "./src/styles";
import type {
  ContactItem,
  ConversationEntry,
  CreationItem,
  ExpenseItem,
  LogEntry,
  ReminderItem,
  ServerSettings,
  TodoItem,
  VoiceGender,
} from "./src/types";

const SESSION_ID = "mobile-default";
const MAX_APP_LOGS = 120;
const HEALTH_CHECK_INTERVAL_MS = 25 * 60 * 1000;
const CHUNK_INTERVAL_MS = 150;
const SILENCE_VAD_MS = 500;

function getStatusLabel(connected: boolean | null): string {
  if (connected === true) return "ONLINE";
  if (connected === false) return "OFFLINE";
  return "INIT";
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
        TIMER // {props.label} · {mins}:{secs}
      </Text>
      <Pressable onPress={props.onCancel}>
        <Text style={styles.timerCancel}>ABORT</Text>
      </Pressable>
    </View>
  );
}

export default function App() {
  const [settings, setSettings] = useState<ServerSettings>(DEFAULT_SETTINGS);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [activeModule, setActiveModule] = useState<HudModuleKey | null>(null);
  const [draftName, setDraftName] = useState(DEFAULT_SETTINGS.assistantName);
  const [draftUrl, setDraftUrl] = useState(DEFAULT_SETTINGS.serverUrl);
  const [draftKey, setDraftKey] = useState(DEFAULT_SETTINGS.apiKey);
  const [draftVoiceGender, setDraftVoiceGender] = useState<VoiceGender>(
    DEFAULT_SETTINGS.voiceGender
  );
  const [savingSettings, setSavingSettings] = useState(false);
  const [clearingMemory, setClearingMemory] = useState(false);
  const [modalError, setModalError] = useState<string | null>(null);
  const [organizerBusy, setOrganizerBusy] = useState(false);

  const [connected, setConnected] = useState<boolean | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [audioLevel, setAudioLevel] = useState(0);
  const [liveTranscript, setLiveTranscript] = useState<string | null>(null);
  const [liveReply, setLiveReply] = useState<string | null>(null);
  const [speakingText, setSpeakingText] = useState<string | null>(null);
  const [thinkingSteps, setThinkingSteps] = useState<ThinkingStepItem[]>([]);
  const [streamBytesSent, setStreamBytesSent] = useState(0);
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
  const wsClientRef = useRef<PersistentWsClient | null>(null);
  const activeAudioQueueRef = useRef<AudioChunkQueue | null>(null);
  const streamTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const streamOffsetRef = useRef<number>(0);
  const autoLoopRef = useRef(false);
  const speechDetectedRef = useRef(false);
  const silenceSinceRef = useRef<number | null>(null);
  const autoStoppingRef = useRef(false);
  const lastHealthCheckRef = useRef<number>(0);
  const hasActiveTimer = activeTimer !== null;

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
    }, 2600);
  }

  useEffect(() => {
    void ensureNotificationPermission();
    void (async () => {
      const saved = await loadSettings();
      setSettings(saved);
      setDraftName(saved.assistantName);
      setDraftUrl(saved.serverUrl);
      setDraftKey(saved.apiKey);
      setDraftVoiceGender(saved.voiceGender);
      if (isConfiguredServerUrl(saved.serverUrl)) {
        const ok = await refreshHealth(saved.serverUrl);
        if (ok) {
          await refreshOrganizerData(saved.serverUrl, saved.apiKey);
        }
      }
    })();
  }, []);

  useEffect(() => {
    wsClientRef.current?.close();
    wsClientRef.current = null;
    setWsConnected(false);

    if (!isConfiguredServerUrl(settings.serverUrl)) {
      return;
    }
    const client = createPersistentWsClient(settings.serverUrl, settings.apiKey);
    wsClientRef.current = client;
    void client
      .connect()
      .then(() => setWsConnected(true))
      .catch(() => setWsConnected(false));

    return () => {
      client.close();
    };
  }, [settings.serverUrl, settings.apiKey]);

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

  async function refreshHealth(url: string): Promise<boolean> {
    lastHealthCheckRef.current = Date.now();
    try {
      const health = await checkHealth(url);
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

  async function handleSaveSettings(): Promise<void> {
    setSavingSettings(true);
    setModalError(null);
    try {
      const next: ServerSettings = {
        assistantName: draftName.trim() || DEFAULT_ASSISTANT_NAME,
        serverUrl: draftUrl.trim() || DEFAULT_SETTINGS.serverUrl,
        apiKey: draftKey.trim(),
        languageMode: "auto",
        voiceGender: draftVoiceGender,
      };
      await saveSettings(next);
      setSettings(next);
      const ok = await refreshHealth(next.serverUrl);
      if (ok) {
        await refreshOrganizerData(next.serverUrl, next.apiKey);
        setSettingsOpen(false);
        showFeedback("Link established & settings saved");
      } else {
        setModalError("Saved, but server is unreachable (HTTP 502 / offline).");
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
      showFeedback("Neural memory wiped");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to clear memory";
      setModalError(msg);
      setErrorMsg(msg);
    } finally {
      setClearingMemory(false);
    }
  }

  async function applyTurnResult(
    result: Awaited<ReturnType<typeof sendVoiceTurn>>,
    alreadyPlayedAudio: boolean
  ): Promise<void> {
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

    if (!alreadyPlayedAudio && result.audio_base64) {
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

  function buildWsCallbacks(audioQueue: AudioChunkQueue): WsTurnCallbacks {
    return {
      onPartialTranscript: (text) => {
        if (text) setLiveTranscript(text);
      },
      onTranscript: (text) => setLiveTranscript(text || "(silence)"),
      onThinkingStep: (step, detail) => {
        setThinkingSteps((prev) => [...prev, { step, detail }]);
      },
      onReply: ({ reply }) => {
        setLiveReply(reply);
      },
      onAudioChunk: (chunkB64, text) => {
        setVoiceState("speaking");
        setSpeakingText((prev) => (prev ? `${prev} ${text}` : text));
        audioQueue.enqueue(chunkB64);
      },
    };
  }

  function startAndroidChunkStreaming(
    recording: Audio.Recording,
    callbacks: WsTurnCallbacks
  ): void {
    if (Platform.OS !== "android" || !wsClientRef.current) return;
    const recUri = recording.getURI();
    if (!recUri) return;

    const client = wsClientRef.current;
    streamOffsetRef.current = 0;
    setStreamBytesSent(0);

    void client
      .startStream({
        filename: "stream.aac",
        sessionId: SESSION_ID,
        languageMode: "auto",
        voiceGender: settings.voiceGender,
        callbacks,
      })
      .then(() => setWsConnected(true))
      .catch(() => setWsConnected(false));

    let reading = false;
    streamTimerRef.current = setInterval(() => {
      if (reading || !client.isConnected()) return;
      reading = true;
      void readRecordingChunk(recUri, streamOffsetRef.current)
        .then((chunk) => {
          if (!chunk) return;
          streamOffsetRef.current = chunk.nextOffset;
          setStreamBytesSent(chunk.nextOffset);
          client.sendChunk(chunk.base64);
        })
        .catch(() => undefined)
        .finally(() => {
          reading = false;
        });
    }, CHUNK_INTERVAL_MS);
  }

  async function beginListening(): Promise<void> {
    if (micStartingRef.current) {
      showFeedback("Microphone is starting...");
      return;
    }
    if (!isConfiguredServerUrl(settings.serverUrl)) {
      addAppLog("warn", "mic_blocked", "Server URL not configured");
      setSettingsOpen(true);
      return;
    }
    micStartingRef.current = true;
    try {
      const granted = await requestMicPermission();
      if (!granted) {
        const permMsg = "Microphone permission is required to record voice.";
        setErrorMsg(permMsg);
        addAppLog("error", "mic_perm_denied", permMsg);
        Alert.alert("Permission Required", permMsg);
        autoLoopRef.current = false;
        return;
      }
      speechDetectedRef.current = false;
      silenceSinceRef.current = null;
      autoStoppingRef.current = false;
      setAudioLevel(0);
      setLiveTranscript(null);
      setLiveReply(null);
      setSpeakingText(null);
      setThinkingSteps([]);
      setStreamBytesSent(0);
      stopChunkStreaming();

      if (recordingRef.current) {
        await stopRecording(recordingRef.current).catch(() => undefined);
        recordingRef.current = null;
      }

      const audioQueue = createAudioChunkQueue();
      activeAudioQueueRef.current = audioQueue;
      const callbacks = buildWsCallbacks(audioQueue);
      const started = await startRecording((level01, db) => {
        setAudioLevel(level01);
        if (!autoLoopRef.current || autoStoppingRef.current) return;

        if (db > -38) {
          speechDetectedRef.current = true;
          silenceSinceRef.current = null;
        } else if (speechDetectedRef.current) {
          silenceSinceRef.current ??= Date.now();
          if (Date.now() - silenceSinceRef.current >= SILENCE_VAD_MS) {
            autoStoppingRef.current = true;
            const active = recordingRef.current;
            recordingRef.current = null;
            if (active) {
              void submitRecordedTurn(active, audioQueue, callbacks);
            }
          }
        }
      });

      recordingRef.current = started.recording;
      if (started.isStreamableAac) {
        startAndroidChunkStreaming(started.recording, callbacks);
      }
      setVoiceState("recording");
      addAppLog("info", "mic_started", started.isStreamableAac ? "150ms AAC stream" : "Standard");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to start recording";
      stopChunkStreaming();
      wsClientRef.current?.abortTurn();
      autoLoopRef.current = false;
      setVoiceState("idle");
      setErrorMsg(msg);
      addAppLog("error", "mic_start_error", msg);
      Alert.alert("Microphone Error", msg);
    } finally {
      micStartingRef.current = false;
    }
  }

  async function executeVoiceTurnTransport(
    audioUri: string,
    audioQueue: AudioChunkQueue,
    callbacks: WsTurnCallbacks
  ) {
    const client = wsClientRef.current;
    try {
      if (!client) {
        throw new Error("Persistent WS not initialized");
      }
      const tail = await readRecordingChunk(audioUri, streamOffsetRef.current).catch(() => null);
      if (tail && tail.nextOffset > streamOffsetRef.current && client.isConnected()) {
        streamOffsetRef.current = tail.nextOffset;
        client.sendChunk(tail.base64);
      }
      const result =
        streamOffsetRef.current > 0 && client.isConnected()
          ? await client.finishStream()
          : await client.sendFileTurn({
              audioUri,
              sessionId: SESSION_ID,
              languageMode: "auto",
              voiceGender: settings.voiceGender,
              callbacks,
            });
      await audioQueue.waitUntilDrained();
      setWsConnected(true);
      addAppLog("info", "voice_ws_ok", "Persistent WS turn completed");
      return { result, streamedChunksPlayed: true };
    } catch (wsErr) {
      audioQueue.stopAll();
      client?.abortTurn();
      setWsConnected(false);
      const wsMsg = wsErr instanceof Error ? wsErr.message : "WS failed";
      addAppLog("warn", "voice_ws_fallback", `${wsMsg}; HTTP fallback`);
      const result = await sendVoiceTurn({
        serverUrl: settings.serverUrl,
        apiKey: settings.apiKey,
        audioUri,
        sessionId: SESSION_ID,
        languageMode: "auto",
        voiceGender: settings.voiceGender,
      });
      return { result, streamedChunksPlayed: false };
    }
  }

  async function submitRecordedTurn(
    activeRecording: Audio.Recording,
    audioQueueArg?: AudioChunkQueue,
    callbacksArg?: WsTurnCallbacks
  ): Promise<void> {
    stopChunkStreaming();
    setAudioLevel(0);
    setVoiceState("processing");
    let openedExternalApp = false;
    const audioQueue = audioQueueArg ?? createAudioChunkQueue();
    activeAudioQueueRef.current = audioQueue;
    const callbacks = callbacksArg ?? buildWsCallbacks(audioQueue);

    try {
      const audioUri = await stopRecording(activeRecording);
      const { result, streamedChunksPlayed } = await executeVoiceTurnTransport(
        audioUri,
        audioQueue,
        callbacks
      );

      setLiveTranscript(null);
      setLiveReply(null);
      setSpeakingText(null);
      setThinkingSteps([]);
      const actionsList = resolveActionsList(result);
      openedExternalApp = actionsList.some((a) =>
        ["call", "whatsapp", "sms", "navigate"].includes(a.type)
      );
      await applyTurnResult(result, streamedChunksPlayed);
    } catch (err) {
      audioQueue.stopAll();
      const msg = err instanceof Error ? err.message : "Voice turn failed";
      setLiveTranscript(null);
      setLiveReply(null);
      setSpeakingText(null);
      setThinkingSteps([]);
      setErrorMsg(msg);
      addAppLog("error", "voice_turn_error", msg);
    } finally {
      setVoiceState("idle");
      if (autoLoopRef.current && !openedExternalApp) {
        void beginListening();
      }
    }
  }

  async function handleSendText(text: string): Promise<void> {
    if (!isConfiguredServerUrl(settings.serverUrl)) {
      setSettingsOpen(true);
      return;
    }
    setErrorMsg(null);
    setThinkingSteps([{ step: "text_tx", detail: `QUERY: "${text.slice(0, 60)}"` }]);
    setVoiceState("processing");
    try {
      const result = await sendTextTurn({
        serverUrl: settings.serverUrl,
        apiKey: settings.apiKey,
        text,
        sessionId: SESSION_ID,
        languageMode: "auto",
        voiceGender: settings.voiceGender,
      });
      setThinkingSteps([]);
      await applyTurnResult(result, false);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Text turn failed";
      setThinkingSteps([]);
      setErrorMsg(msg);
      addAppLog("error", "text_turn_error", msg);
    } finally {
      setVoiceState("idle");
    }
  }

  async function handleMicPress(): Promise<void> {
    if (voiceState === "processing") return;
    setErrorMsg(null);

    if (voiceState === "speaking") {
      activeAudioQueueRef.current?.stopAll();
      await stopPlayback();
      setSpeakingText(null);
      setVoiceState("idle");
      autoLoopRef.current = true;
      await beginListening();
      return;
    }

    if (voiceState === "idle") {
      autoLoopRef.current = true;
      await beginListening();
      return;
    }

    autoLoopRef.current = false;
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

  async function handleReconnect(): Promise<void> {
    showFeedback("Reconnecting to server...");
    const ok = await refreshHealth(settings.serverUrl);
    if (ok) {
      await refreshOrganizerData(settings.serverUrl, settings.apiKey);
      if (wsClientRef.current) {
        await wsClientRef.current
          .connect()
          .then(() => setWsConnected(true))
          .catch(() => setWsConnected(false));
      }
      showFeedback("Connected!");
    }
  }

  async function handleToggleVoiceGender(): Promise<void> {
    const nextGender: VoiceGender = settings.voiceGender === "male" ? "female" : "male";
    const next: ServerSettings = { ...settings, voiceGender: nextGender };
    setSettings(next);
    setDraftVoiceGender(nextGender);
    await saveSettings(next);
    showFeedback(`Voice switched to ${nextGender.toUpperCase()}`);
    addAppLog("info", "voice_gender", `Switched to ${nextGender}`);
  }

  function handleOpenModule(mod: HudModuleKey): void {
    setActiveModule(mod);
    if (connected) {
      void refreshOrganizerData(settings.serverUrl, settings.apiKey);
      if (mod === "logs" && logSource === "server") {
        void refreshServerLogs(settings.serverUrl, settings.apiKey);
      }
    }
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
              {settings.assistantName.toUpperCase()} {"// OS"}
            </Text>
            <Text style={styles.subtitle} numberOfLines={1} ellipsizeMode="middle">
              {settings.serverUrl}
            </Text>
          </View>
          <View style={styles.headerRight}>
            <Pressable
              style={[styles.statusPill, getStatusPillStyle(connected)]}
              onPress={() => void handleReconnect()}
            >
              <Text style={styles.statusText}>{getStatusLabel(connected)}</Text>
            </Pressable>
            <Pressable style={styles.settingsBtn} onPress={() => setSettingsOpen(true)}>
              <Text style={styles.settingsBtnText}>CFG</Text>
            </Pressable>
          </View>
        </View>

        {errorMsg ? (
          <Pressable style={styles.errorBanner} onPress={() => void handleReconnect()}>
            <Text style={styles.errorText}>{errorMsg} (Tap to retry)</Text>
          </Pressable>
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

        <VoiceTab
          assistantName={settings.assistantName}
          history={history}
          voiceState={voiceState}
          audioLevel={audioLevel}
          liveTranscript={liveTranscript}
          liveReply={liveReply}
          speakingText={speakingText}
          thinkingSteps={thinkingSteps}
          streamBytesSent={streamBytesSent}
          wsConnected={wsConnected}
          voiceGender={settings.voiceGender}
          onToggleVoiceGender={() => void handleToggleVoiceGender()}
          onOpenModule={handleOpenModule}
          onMicPress={() => void handleMicPress()}
          onSendText={(txt) => void handleSendText(txt)}
          onReplay={(b64, txt) => void handleReplay(b64, txt)}
        />
      </KeyboardAvoidingView>

      <HudDrawer
        activeModule={activeModule}
        busy={organizerBusy}
        todos={todos}
        newTodo={newTodo}
        reminders={reminders}
        expenses={expenses}
        expenseAmount={expenseAmount}
        expenseDesc={expenseDesc}
        creations={creations}
        studioFilter={studioFilter}
        contacts={contacts}
        contactName={contactName}
        contactPhone={contactPhone}
        appLogs={appLogs}
        serverLogs={serverLogs}
        logSource={logSource}
        loadingLogs={loadingLogs}
        onClose={() => setActiveModule(null)}
        onChangeNewTodo={setNewTodo}
        onAddTodo={() => {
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
        onToggleTodo={(item) =>
          void runOrganizerAction(
            () =>
              toggleTodo(settings.serverUrl, settings.apiKey, item.id, !item.done).then(
                () => undefined
              ),
            "Could not update to-do",
            item.done ? "Task reopened" : "Task completed"
          )
        }
        onDeleteTodo={(id) =>
          void runOrganizerAction(
            () => deleteTodo(settings.serverUrl, settings.apiKey, id).then(() => undefined),
            "Could not delete to-do",
            "Task deleted"
          )
        }
        onToggleReminder={(item) =>
          void runOrganizerAction(
            () =>
              toggleReminder(settings.serverUrl, settings.apiKey, item.id, !item.done).then(
                () => undefined
              ),
            "Could not update reminder",
            item.done ? "Reminder reopened" : "Reminder completed"
          )
        }
        onDeleteReminder={(id) =>
          void runOrganizerAction(
            () => deleteReminder(settings.serverUrl, settings.apiKey, id).then(() => undefined),
            "Could not delete reminder",
            "Reminder deleted"
          )
        }
        onChangeExpenseAmount={setExpenseAmount}
        onChangeExpenseDesc={setExpenseDesc}
        onAddExpense={() => {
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
        onDeleteExpense={(id) =>
          void runOrganizerAction(
            () => deleteExpense(settings.serverUrl, settings.apiKey, id).then(() => undefined),
            "Could not delete expense",
            "Expense deleted"
          )
        }
        onChangeStudioFilter={setStudioFilter}
        onDeleteCreation={(id) =>
          void runOrganizerAction(
            () => deleteCreation(settings.serverUrl, settings.apiKey, id).then(() => undefined),
            "Could not delete item",
            "Creation deleted"
          )
        }
        onChangeContactName={setContactName}
        onChangeContactPhone={setContactPhone}
        onSaveContact={() => {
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
        onDeleteContact={(id) =>
          void runOrganizerAction(
            () => deleteContact(settings.serverUrl, settings.apiKey, id).then(() => undefined),
            "Could not delete contact",
            "Contact deleted"
          )
        }
        onChangeLogSource={(src) => {
          setLogSource(src);
          if (src === "server" && connected) {
            void refreshServerLogs(settings.serverUrl, settings.apiKey);
          }
        }}
        onRefreshServerLogs={() => void refreshServerLogs(settings.serverUrl, settings.apiKey)}
        onClearAppLogs={() => setAppLogs([])}
      />

      <SettingsModal
        visible={settingsOpen}
        draftName={draftName}
        draftUrl={draftUrl}
        draftKey={draftKey}
        draftVoiceGender={draftVoiceGender}
        saving={savingSettings}
        clearing={clearingMemory}
        modalError={modalError}
        onChangeName={setDraftName}
        onChangeUrl={setDraftUrl}
        onChangeKey={setDraftKey}
        onChangeVoiceGender={setDraftVoiceGender}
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
