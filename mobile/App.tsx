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
  fetchAuditLogs,
  fetchContacts,
  fetchCreations,
  fetchExpenses,
  fetchLlmSettings,
  fetchReminders,
  fetchServerLogs,
  fetchTodos,
  sendTextTurn,
  sendVoiceTurn,
  toggleReminder,
  toggleTodo,
  updateLlmSettings,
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
import {
  ALLOWED_LANGUAGE_MODES,
  type AuditCategory,
  type AuditLogItem,
  type AuditSummary,
  type ContactItem,
  type ConversationEntry,
  type CreationItem,
  type ExpenseItem,
  type LanguageMode,
  type LlmProvider,
  type LlmSettings,
  type LlmSettingsUpdate,
  type LogEntry,
  type ReminderItem,
  type ServerSettings,
  type TodoItem,
  type VoiceGender,
} from "./src/types";

const SESSION_ID = "mobile-default";
const MAX_APP_LOGS = 120;
const MAX_HISTORY_ENTRIES = 50;
const HEALTH_CHECK_INTERVAL_MS = 25 * 60 * 1000;
const CHUNK_INTERVAL_MS = 150;
const SILENCE_VAD_MS = 750;
const MAX_RECORD_MS = 15000;
const NO_SPEECH_TIMEOUT_MS = 5500;
const NOISE_CALIBRATION_MS = 400;
const DEFAULT_SPEECH_THRESHOLD_DB = -38;
const OLLAMA_DEFAULT_BASE_URL = "http://127.0.0.1:11434";
const OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1";
const CLAUDE_DEFAULT_BASE_URL = "https://api.anthropic.com";
const GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta";
const DEFAULT_PROVIDER_MODELS: Record<LlmProvider, string> = {
  none: "qwen2.5:3b",
  ollama: "gemma3:1b",
  gemini: "gemini-2.0-flash",
  openai: "gpt-4o-mini",
  claude: "claude-3-5-haiku-latest",
};
const DEFAULT_LLM_SETTINGS: LlmSettings = {
  llm_provider: "ollama",
  llm_model: DEFAULT_PROVIDER_MODELS.ollama,
  has_llm_api_key: false,
  llm_base_url: OLLAMA_DEFAULT_BASE_URL,
  llm_timeout_s: 30,
  llm_max_tokens: 256,
  llm_memory_turns: 8,
};

function normalizeComparableUrl(url: string): string {
  let cleaned = url.trim().toLowerCase();
  while (cleaned.endsWith("/")) {
    cleaned = cleaned.slice(0, -1);
  }
  return cleaned;
}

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
  return (
    Boolean(trimmed) &&
    trimmed !== DEFAULT_SERVER_PLACEHOLDER &&
    !trimmed.includes("YOUR_INTABOX_IP")
  );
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
  const [draftLanguageMode, setDraftLanguageMode] = useState<LanguageMode>(
    DEFAULT_SETTINGS.languageMode
  );
  const [supportedLanguages, setSupportedLanguages] = useState<readonly LanguageMode[]>(
    ALLOWED_LANGUAGE_MODES
  );
  const [languageNote, setLanguageNote] = useState<string | null>(null);
  const [savingSettings, setSavingSettings] = useState(false);
  const [clearingMemory, setClearingMemory] = useState(false);
  const [loadingLlmSettings, setLoadingLlmSettings] = useState(false);
  const [llmSynced, setLlmSynced] = useState(false);
  const [hasServerLlmKey, setHasServerLlmKey] = useState(false);
  const [draftClearLlmKey, setDraftClearLlmKey] = useState(false);
  const [draftLlmProvider, setDraftLlmProvider] = useState<LlmProvider>("ollama");
  const [draftLlmModel, setDraftLlmModel] = useState(DEFAULT_PROVIDER_MODELS.ollama);
  const [draftLlmApiKey, setDraftLlmApiKey] = useState("");
  const [draftLlmBaseUrl, setDraftLlmBaseUrl] = useState(OLLAMA_DEFAULT_BASE_URL);
  const [draftLlmTimeoutS, setDraftLlmTimeoutS] = useState("15");
  const [draftLlmMaxTokens, setDraftLlmMaxTokens] = useState("256");
  const [draftLlmMemoryTurns, setDraftLlmMemoryTurns] = useState("8");
  const [llmDirty, setLlmDirty] = useState(false);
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
  const [auditItems, setAuditItems] = useState<AuditLogItem[]>([]);
  const [auditSummary, setAuditSummary] = useState<AuditSummary>({
    total: 0,
    ok: 0,
    warn: 0,
    error: 0,
    by_category: {},
  });
  const [auditCategory, setAuditCategory] = useState<AuditCategory>("all");
  const [loadingAudit, setLoadingAudit] = useState(false);
  const [handsFreeLoop, setHandsFreeLoop] = useState(true);
  const [activeTimer, setActiveTimer] = useState<{
    remaining: number;
    endAtMs: number;
    label: string;
    notificationId?: string | null;
  } | null>(null);

  const recordingRef = useRef<Audio.Recording | null>(null);
  const micStartingRef = useRef(false);
  const feedbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const wsClientRef = useRef<PersistentWsClient | null>(null);
  const activeAudioQueueRef = useRef<AudioChunkQueue | null>(null);
  const activeCallbacksRef = useRef<WsTurnCallbacks | null>(null);
  const streamTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const streamStartPromiseRef = useRef<Promise<boolean> | null>(null);
  const chunkReadPromiseRef = useRef<Promise<void> | null>(null);
  const streamCancelledRef = useRef(false);
  const streamOffsetRef = useRef<number>(0);
  const turnTokenRef = useRef<number>(0);
  const autoLoopRef = useRef(false);
  const speechDetectedRef = useRef(false);
  const silenceSinceRef = useRef<number | null>(null);
  const autoStoppingRef = useRef(false);
  const recordStartMsRef = useRef<number>(0);
  const noiseSamplesRef = useRef<number[]>([]);
  const adaptiveThresholdRef = useRef<number>(DEFAULT_SPEECH_THRESHOLD_DB);
  const lastHealthCheckRef = useRef<number>(0);
  const lastSyncedLlmRef = useRef<LlmSettings | null>(null);
  const syncRequestIdRef = useRef<number>(0);
  const llmSyncAbortRef = useRef<AbortController | null>(null);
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
      setDraftLanguageMode(saved.languageMode);
      if (isConfiguredServerUrl(saved.serverUrl)) {
        const ok = await refreshHealth(saved.serverUrl);
        if (ok) {
          await Promise.all([
            refreshOrganizerData(saved.serverUrl, saved.apiKey),
            syncLlmFromServer(saved.serverUrl, saved.apiKey, { surfaceAuthBanner: true }),
          ]);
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
        const left = Math.max(0, Math.ceil((prev.endAtMs - Date.now()) / 1000));
        if (left <= 0) {
          Alert.alert("Timer Done", `${prev.label} finished!`);
          return null;
        }
        return { ...prev, remaining: left };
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
      if (health.allowed_languages && health.allowed_languages.length > 0) {
        setSupportedLanguages(health.allowed_languages);
      }
      if (health.language_note) {
        setLanguageNote(health.language_note);
      }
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

  async function refreshAuditLogs(
    url: string,
    key: string,
    category: AuditCategory = auditCategory
  ): Promise<void> {
    setLoadingAudit(true);
    try {
      const res = await fetchAuditLogs(url, key, category, 120);
      setAuditItems(res.items);
      setAuditSummary(res.summary);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to fetch audit trail";
      addAppLog("error", "audit_fetch_error", msg);
      setErrorMsg(msg);
    } finally {
      setLoadingAudit(false);
    }
  }

  function applyRemoteLlmSettings(remote: LlmSettings): void {
    lastSyncedLlmRef.current = remote;
    setHasServerLlmKey(remote.has_llm_api_key);
    setDraftLlmProvider(remote.llm_provider);
    setDraftLlmModel(remote.llm_model);
    setDraftLlmApiKey("");
    setDraftClearLlmKey(false);
    setDraftLlmBaseUrl(remote.llm_base_url);
    setDraftLlmTimeoutS(String(remote.llm_timeout_s));
    setDraftLlmMaxTokens(String(remote.llm_max_tokens));
    setDraftLlmMemoryTurns(String(remote.llm_memory_turns));
    if (remote.supported_languages && remote.supported_languages.length > 0) {
      const langs = remote.supported_languages;
      setSupportedLanguages(langs);
      setDraftLanguageMode((prev) => (langs.includes(prev) ? prev : langs[0]));
      setSettings((prev) =>
        langs.includes(prev.languageMode) ? prev : { ...prev, languageMode: langs[0] }
      );
    }
    if (remote.language_note) {
      setLanguageNote(remote.language_note);
    }
    setLlmSynced(true);
    setLlmDirty(false);
  }

  function restoreLlmDraftsFromSnapshot(): void {
    const snap = lastSyncedLlmRef.current;
    if (snap) {
      applyRemoteLlmSettings(snap);
      return;
    }
    setHasServerLlmKey(false);
    setDraftLlmProvider(DEFAULT_LLM_SETTINGS.llm_provider);
    setDraftLlmModel(DEFAULT_LLM_SETTINGS.llm_model);
    setDraftLlmApiKey("");
    setDraftClearLlmKey(false);
    setDraftLlmBaseUrl(DEFAULT_LLM_SETTINGS.llm_base_url);
    setDraftLlmTimeoutS(String(DEFAULT_LLM_SETTINGS.llm_timeout_s));
    setDraftLlmMaxTokens(String(DEFAULT_LLM_SETTINGS.llm_max_tokens));
    setDraftLlmMemoryTurns(String(DEFAULT_LLM_SETTINGS.llm_memory_turns));
    setLlmSynced(false);
    setLlmDirty(false);
  }

  function cancelPendingLlmSync(): void {
    syncRequestIdRef.current += 1;
    llmSyncAbortRef.current?.abort();
    llmSyncAbortRef.current = null;
    setLoadingLlmSettings(false);
  }

  function reportLlmSyncError(
    err: unknown,
    opts?: { showErrorsInModal?: boolean; surfaceAuthBanner?: boolean }
  ): void {
    setLlmSynced(false);
    const msg = err instanceof Error ? err.message : "Failed to load LLM settings";
    if (opts?.showErrorsInModal) {
      setModalError(msg);
    }
    if (opts?.surfaceAuthBanner && msg.includes("401")) {
      setErrorMsg(msg);
    }
  }

  async function syncLlmFromServer(
    url: string,
    key: string,
    opts?: { showErrorsInModal?: boolean; surfaceAuthBanner?: boolean }
  ): Promise<boolean> {
    if (!isConfiguredServerUrl(url)) {
      return false;
    }
    const reqId = ++syncRequestIdRef.current;
    llmSyncAbortRef.current?.abort();
    const controller = new AbortController();
    llmSyncAbortRef.current = controller;
    setLoadingLlmSettings(true);
    try {
      const remote = await fetchLlmSettings(url, key, controller.signal);
      if (reqId !== syncRequestIdRef.current) {
        return false;
      }
      applyRemoteLlmSettings(remote);
      return true;
    } catch (err) {
      const isCurrent = reqId === syncRequestIdRef.current;
      const isAbort = err instanceof Error && err.name === "AbortError";
      if (isCurrent && !isAbort) {
        reportLlmSyncError(err, opts);
      }
      return false;
    } finally {
      if (reqId === syncRequestIdRef.current) {
        llmSyncAbortRef.current = null;
        setLoadingLlmSettings(false);
      }
    }
  }

  function handleOpenSettings(): void {
    setDraftName(settings.assistantName);
    setDraftUrl(settings.serverUrl);
    setDraftKey(settings.apiKey);
    setDraftVoiceGender(settings.voiceGender);
    setDraftLanguageMode(settings.languageMode);
    restoreLlmDraftsFromSnapshot();
    setModalError(null);
    setSettingsOpen(true);
    if (isConfiguredServerUrl(settings.serverUrl)) {
      void syncLlmFromServer(settings.serverUrl, settings.apiKey, { showErrorsInModal: true });
    }
  }

  function handleChangeDraftUrl(val: string): void {
    setDraftUrl(val);
    cancelPendingLlmSync();
    setLlmSynced(false);
    setHasServerLlmKey(false);
    setDraftClearLlmKey(false);
    setLlmDirty(false);
  }

  function handleChangeDraftKey(val: string): void {
    setDraftKey(val);
    cancelPendingLlmSync();
    setLlmSynced(false);
    setHasServerLlmKey(false);
  }

  function handleChangeLlmProvider(nextProvider: LlmProvider): void {
    const prevProvider = draftLlmProvider;
    setDraftLlmProvider(nextProvider);
    setLlmDirty(true);

    const currentUrl = draftLlmBaseUrl.trim();
    const isDefaultUrl =
      !currentUrl ||
      currentUrl === OLLAMA_DEFAULT_BASE_URL ||
      currentUrl === OPENAI_DEFAULT_BASE_URL ||
      currentUrl === CLAUDE_DEFAULT_BASE_URL ||
      currentUrl === GEMINI_DEFAULT_BASE_URL;
    if (nextProvider === "openai" && isDefaultUrl) {
      setDraftLlmBaseUrl(OPENAI_DEFAULT_BASE_URL);
    } else if (nextProvider === "claude" && isDefaultUrl) {
      setDraftLlmBaseUrl(CLAUDE_DEFAULT_BASE_URL);
    } else if (nextProvider === "gemini" && isDefaultUrl) {
      setDraftLlmBaseUrl(GEMINI_DEFAULT_BASE_URL);
    } else if (nextProvider === "ollama" && isDefaultUrl) {
      setDraftLlmBaseUrl(OLLAMA_DEFAULT_BASE_URL);
    }

    const currentModel = draftLlmModel.trim();
    if (!currentModel || currentModel === DEFAULT_PROVIDER_MODELS[prevProvider]) {
      setDraftLlmModel(DEFAULT_PROVIDER_MODELS[nextProvider]);
    }
  }

  function buildValidatedLlmPayload(): { payload?: LlmSettingsUpdate; error?: string } {
    const model = draftLlmModel.trim();
    if (!model) {
      return { error: "LLM model cannot be empty." };
    }
    const baseUrl = draftLlmBaseUrl.trim();
    if (!/^https?:\/\/\S+$/i.test(baseUrl)) {
      return { error: "LLM Base URL must be a valid http:// or https:// URL without spaces." };
    }

    const timeoutRaw = draftLlmTimeoutS.trim();
    const timeoutS = Number(timeoutRaw);
    if (!timeoutRaw || !Number.isFinite(timeoutS) || timeoutS < 1 || timeoutS > 120) {
      return { error: "LLM timeout must be between 1 and 120 seconds." };
    }

    const maxTokensRaw = draftLlmMaxTokens.trim();
    if (!/^\d+$/.test(maxTokensRaw)) {
      return { error: "Max tokens must be a whole number from 16 to 2048." };
    }
    const maxTokens = Number(maxTokensRaw);
    if (maxTokens < 16 || maxTokens > 2048) {
      return { error: "Max tokens must be a whole number from 16 to 2048." };
    }

    const memoryTurnsRaw = draftLlmMemoryTurns.trim();
    if (!/^\d+$/.test(memoryTurnsRaw)) {
      return { error: "Memory turns must be a whole number from 0 to 30." };
    }
    const memoryTurns = Number(memoryTurnsRaw);
    if (memoryTurns < 0 || memoryTurns > 30) {
      return { error: "Memory turns must be a whole number from 0 to 30." };
    }

    const enteredKey = draftLlmApiKey.trim();
    const needsKey =
      draftLlmProvider === "gemini" ||
      draftLlmProvider === "openai" ||
      draftLlmProvider === "claude";
    const serverRetainsKey = llmSynced && hasServerLlmKey && !draftClearLlmKey;
    if (needsKey && llmSynced && !enteredKey && !serverRetainsKey) {
      return { error: `LLM provider '${draftLlmProvider}' requires an API key.` };
    }

    const snap = lastSyncedLlmRef.current;
    if (llmSynced && hasServerLlmKey && !enteredKey && !draftClearLlmKey && snap) {
      const providerChanged = draftLlmProvider !== snap.llm_provider;
      const urlChanged =
        normalizeComparableUrl(baseUrl) !== normalizeComparableUrl(snap.llm_base_url);
      if (providerChanged || urlChanged) {
        return {
          error: "Re-enter LLM API key or tap Clear when changing provider or base URL.",
        };
      }
    }

    return {
      payload: {
        llm_provider: draftLlmProvider,
        llm_model: model,
        llm_api_key: enteredKey || null,
        clear_llm_api_key: draftClearLlmKey && !enteredKey,
        llm_base_url: baseUrl,
        llm_timeout_s: timeoutS,
        llm_max_tokens: maxTokens,
        llm_memory_turns: memoryTurns,
      },
    };
  }

  async function pushOrSyncLlmOnSave(
    next: ServerSettings,
    llmPayload: LlmSettingsUpdate | undefined
  ): Promise<boolean> {
    if (llmPayload) {
      try {
        const updated = await updateLlmSettings(next.serverUrl, next.apiKey, llmPayload);
        applyRemoteLlmSettings(updated);
        return true;
      } catch (err) {
        setModalError(err instanceof Error ? err.message : "Failed to update LLM settings on server");
        return false;
      }
    }
    if (!isConfiguredServerUrl(next.serverUrl)) {
      return true;
    }
    return syncLlmFromServer(next.serverUrl, next.apiKey, { showErrorsInModal: true });
  }

  async function handleSaveSettings(): Promise<void> {
    setModalError(null);
    cancelPendingLlmSync();
    const rawUrl = draftUrl.trim() || DEFAULT_SETTINGS.serverUrl;
    if (rawUrl !== DEFAULT_SERVER_PLACEHOLDER && !/^https?:\/\/\S+$/i.test(rawUrl)) {
      setModalError("Backend Server URL must start with http:// or https:// without spaces.");
      return;
    }

    let llmPayload: LlmSettingsUpdate | undefined;
    if (llmDirty) {
      const validated = buildValidatedLlmPayload();
      if (validated.error || !validated.payload) {
        setModalError(validated.error ?? "Invalid LLM settings.");
        return;
      }
      llmPayload = validated.payload;
    }

    setSavingSettings(true);
    try {
      const nextLang = supportedLanguages.includes(draftLanguageMode)
        ? draftLanguageMode
        : (supportedLanguages[0] ?? "auto");
      const next: ServerSettings = {
        assistantName: draftName.trim() || DEFAULT_ASSISTANT_NAME,
        serverUrl: rawUrl,
        apiKey: draftKey.trim(),
        languageMode: nextLang,
        voiceGender: draftVoiceGender,
      };
      const ok = await refreshHealth(next.serverUrl);
      if (!ok) {
        setModalError(`Cannot connect to ${next.serverUrl}. Check URL and server status.`);
        return;
      }
      if (!(await pushOrSyncLlmOnSave(next, llmPayload))) {
        return;
      }

      await saveSettings(next);
      setSettings(next);
      await refreshOrganizerData(next.serverUrl, next.apiKey);
      setSettingsOpen(false);
      showFeedback("Link established & settings saved");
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
      audioChunks: result.audio_chunks,
      createdAt: new Date().toLocaleTimeString(),
    };
    setHistory((prev) => [entry, ...prev].slice(0, MAX_HISTORY_ENTRIES));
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
          const endAtMs = Date.now() + seconds * 1000;
          setActiveTimer((prev) => {
            if (prev?.notificationId) {
              void cancelScheduledNotification(prev.notificationId);
            }
            return { remaining: seconds, endAtMs, label, notificationId: null };
          });
          void scheduleTimerNotification(label, seconds).then((notificationId) => {
            setActiveTimer((prev) => (prev ? { ...prev, notificationId } : null));
          });
        },
      });
      await refreshOrganizerData(settings.serverUrl, settings.apiKey);
    }
  }

  function stopChunkStreaming(): void {
    streamCancelledRef.current = true;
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
    const client = wsClientRef.current;
    if (!client.isConnected()) return;
    const recUri = recording.getURI();
    if (!recUri) return;

    streamOffsetRef.current = 0;
    setStreamBytesSent(0);

    const startPromise = (async (): Promise<boolean> => {
      if (streamCancelledRef.current || recordingRef.current !== recording) {
        return false;
      }
      try {
        await client.startStream({
          filename: "stream.aac",
          sessionId: SESSION_ID,
          languageMode: settings.languageMode,
          voiceGender: settings.voiceGender,
          callbacks,
        });
        setWsConnected(true);
      } catch {
        setWsConnected(false);
        return false;
      }

      if (streamCancelledRef.current || recordingRef.current !== recording) {
        return false;
      }

      streamTimerRef.current = setInterval(() => {
        if (chunkReadPromiseRef.current || streamCancelledRef.current || !client.isConnected()) {
          return;
        }
        const readTask = readRecordingChunk(recUri, streamOffsetRef.current)
          .then((chunk) => {
            if (!chunk || streamCancelledRef.current) return;
            streamOffsetRef.current = chunk.nextOffset;
            setStreamBytesSent(chunk.nextOffset);
            client.sendChunk(chunk.base64);
          })
          .catch(() => undefined)
          .finally(() => {
            if (chunkReadPromiseRef.current === readTask) {
              chunkReadPromiseRef.current = null;
            }
          });
        chunkReadPromiseRef.current = readTask;
      }, CHUNK_INTERVAL_MS);
      return true;
    })();
    streamStartPromiseRef.current = startPromise;
  }

  async function cancelSilentRecording(active: Audio.Recording): Promise<void> {
    stopChunkStreaming();
    wsClientRef.current?.abortTurn();
    autoLoopRef.current = false;
    await stopRecording(active).catch(() => undefined);
    setAudioLevel(0);
    setLiveTranscript(null);
    setVoiceState("idle");
    showFeedback("No speech detected — tap core to speak");
    addAppLog("info", "mic_silence_timeout", "Auto-stopped after 5.5s silence");
  }

  function updateAdaptiveNoiseThreshold(db: number, elapsedMs: number): void {
    if (elapsedMs <= NOISE_CALIBRATION_MS && !speechDetectedRef.current) {
      noiseSamplesRef.current.push(db);
      const count = noiseSamplesRef.current.length;
      if (count > 0) {
        const avgNoise = noiseSamplesRef.current.reduce((a, b) => a + b, 0) / count;
        adaptiveThresholdRef.current = Math.max(-42, Math.min(-24, avgNoise + 10));
      }
    }
  }

  function handleVadMeterSample(
    db: number,
    myTurnId: number,
    audioQueue: AudioChunkQueue,
    callbacks: WsTurnCallbacks
  ): void {
    if (autoStoppingRef.current) return;
    const elapsedMs = Date.now() - recordStartMsRef.current;
    updateAdaptiveNoiseThreshold(db, elapsedMs);

    if (elapsedMs >= MAX_RECORD_MS) {
      autoStoppingRef.current = true;
      const active = recordingRef.current;
      recordingRef.current = null;
      if (active) {
        void submitRecordedTurn(active, audioQueue, callbacks, myTurnId);
      }
      return;
    }

    if (db > adaptiveThresholdRef.current) {
      speechDetectedRef.current = true;
      silenceSinceRef.current = null;
      return;
    }

    if (!autoLoopRef.current) return;

    if (!speechDetectedRef.current) {
      if (elapsedMs >= NO_SPEECH_TIMEOUT_MS) {
        autoStoppingRef.current = true;
        const active = recordingRef.current;
        recordingRef.current = null;
        if (active) {
          void cancelSilentRecording(active);
        }
      }
      return;
    }

    silenceSinceRef.current ??= Date.now();
    if (Date.now() - silenceSinceRef.current >= SILENCE_VAD_MS) {
      autoStoppingRef.current = true;
      const active = recordingRef.current;
      recordingRef.current = null;
      if (active) {
        void submitRecordedTurn(active, audioQueue, callbacks, myTurnId);
      }
    }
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
    const myTurnId = ++turnTokenRef.current;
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
      recordStartMsRef.current = Date.now();
      noiseSamplesRef.current = [];
      adaptiveThresholdRef.current = DEFAULT_SPEECH_THRESHOLD_DB;
      streamCancelledRef.current = false;
      streamOffsetRef.current = 0;
      streamStartPromiseRef.current = null;
      chunkReadPromiseRef.current = null;
      setAudioLevel(0);
      setLiveTranscript(null);
      setLiveReply(null);
      setSpeakingText(null);
      setThinkingSteps([]);
      setStreamBytesSent(0);
      if (streamTimerRef.current) {
        clearInterval(streamTimerRef.current);
        streamTimerRef.current = null;
      }

      if (recordingRef.current) {
        await stopRecording(recordingRef.current).catch(() => undefined);
        recordingRef.current = null;
      }

      const audioQueue = createAudioChunkQueue();
      activeAudioQueueRef.current = audioQueue;
      const callbacks = buildWsCallbacks(audioQueue);
      activeCallbacksRef.current = callbacks;
      const started = await startRecording((level01, db) => {
        setAudioLevel(level01);
        handleVadMeterSample(db, myTurnId, audioQueue, callbacks);
      });

      if (turnTokenRef.current !== myTurnId) {
        await stopRecording(started.recording).catch(() => undefined);
        return;
      }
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
      const pendingStart = streamStartPromiseRef.current;
      streamStartPromiseRef.current = null;
      const streamStarted = pendingStart ? await pendingStart.catch(() => false) : false;
      if (chunkReadPromiseRef.current) {
        await chunkReadPromiseRef.current.catch(() => undefined);
      }
      if (streamStarted && streamOffsetRef.current > 0 && client.isConnected()) {
        const tail = await readRecordingChunk(audioUri, streamOffsetRef.current).catch(() => null);
        if (tail && tail.nextOffset > streamOffsetRef.current && client.isConnected()) {
          streamOffsetRef.current = tail.nextOffset;
          client.sendChunk(tail.base64);
        }
      }
      const result =
        streamStarted && streamOffsetRef.current > 0 && client.isConnected()
          ? await client.finishStream()
          : await client.sendFileTurn({
              audioUri,
              sessionId: SESSION_ID,
              languageMode: settings.languageMode,
              voiceGender: settings.voiceGender,
              callbacks,
            });
      await audioQueue.waitUntilDrained();
      setWsConnected(true);
      addAppLog("info", "voice_ws_ok", "Persistent WS turn completed");
      return { result, streamedChunksPlayed: true };
    } catch (wsErr) {
      audioQueue.stopAll();
      await stopPlayback();
      client?.abortTurn();
      setWsConnected(false);
      setSpeakingText(null);
      setVoiceState("processing");
      const wsMsg = wsErr instanceof Error ? wsErr.message : "WS failed";
      addAppLog("warn", "voice_ws_fallback", `${wsMsg}; HTTP fallback`);
      const result = await sendVoiceTurn({
        serverUrl: settings.serverUrl,
        apiKey: settings.apiKey,
        audioUri,
        sessionId: SESSION_ID,
        languageMode: settings.languageMode,
        voiceGender: settings.voiceGender,
      });
      return { result, streamedChunksPlayed: false };
    }
  }

  async function submitRecordedTurn(
    activeRecording: Audio.Recording,
    audioQueueArg?: AudioChunkQueue,
    callbacksArg?: WsTurnCallbacks,
    turnIdArg?: number
  ): Promise<void> {
    const turnId = turnIdArg ?? turnTokenRef.current;
    stopChunkStreaming();
    setAudioLevel(0);
    setVoiceState("processing");
    let openedExternalApp = false;
    const audioQueue = audioQueueArg ?? activeAudioQueueRef.current ?? createAudioChunkQueue();
    activeAudioQueueRef.current = audioQueue;
    const callbacks = callbacksArg ?? activeCallbacksRef.current ?? buildWsCallbacks(audioQueue);

    try {
      const audioUri = await stopRecording(activeRecording);
      if (turnTokenRef.current !== turnId) return;
      const { result, streamedChunksPlayed } = await executeVoiceTurnTransport(
        audioUri,
        audioQueue,
        callbacks
      );
      if (turnTokenRef.current !== turnId) return;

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
      if (turnTokenRef.current !== turnId) return;
      audioQueue.stopAll();
      await stopPlayback();
      autoLoopRef.current = false;
      const msg = err instanceof Error ? err.message : "Voice turn failed";
      setLiveTranscript(null);
      setLiveReply(null);
      setSpeakingText(null);
      setThinkingSteps([]);
      setErrorMsg(msg);
      addAppLog("error", "voice_turn_error", msg);
    } finally {
      if (turnTokenRef.current === turnId) {
        setVoiceState("idle");
        if (autoLoopRef.current && !openedExternalApp) {
          void beginListening();
        }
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
        languageMode: settings.languageMode,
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

  async function cancelActiveProcessingTurn(): Promise<void> {
    turnTokenRef.current += 1;
    autoLoopRef.current = false;
    stopChunkStreaming();
    activeAudioQueueRef.current?.stopAll();
    await stopPlayback();
    wsClientRef.current?.abortTurn();
    setLiveTranscript(null);
    setLiveReply(null);
    setSpeakingText(null);
    setThinkingSteps([]);
    setVoiceState("idle");
    showFeedback("Turn cancelled");
    addAppLog("info", "turn_cancelled", "User aborted in-flight processing turn");
  }

  async function handleMicPress(): Promise<void> {
    setErrorMsg(null);
    if (voiceState === "processing") {
      await cancelActiveProcessingTurn();
      return;
    }

    if (voiceState === "speaking") {
      turnTokenRef.current += 1;
      activeAudioQueueRef.current?.stopAll();
      await stopPlayback();
      wsClientRef.current?.abortTurn();
      setSpeakingText(null);
      setVoiceState("idle");
      autoLoopRef.current = handsFreeLoop;
      await beginListening();
      return;
    }

    if (voiceState === "idle") {
      autoLoopRef.current = handsFreeLoop;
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
    await submitRecordedTurn(
      activeRecording,
      activeAudioQueueRef.current ?? undefined,
      activeCallbacksRef.current ?? undefined,
      turnTokenRef.current
    );
  }

  async function handleReplay(entry: ConversationEntry): Promise<void> {
    if (voiceState !== "idle") return;
    let chunks: string[] = [];
    if (entry.audioChunks && entry.audioChunks.length > 0) {
      chunks = entry.audioChunks;
    } else if (entry.audioBase64) {
      chunks = [entry.audioBase64];
    }
    if (chunks.length === 0) return;

    const replayTurnId = ++turnTokenRef.current;
    setVoiceState("speaking");
    setSpeakingText(entry.reply);
    const replayQueue = createAudioChunkQueue();
    activeAudioQueueRef.current = replayQueue;
    try {
      for (const b64 of chunks) {
        replayQueue.enqueue(b64);
      }
      await replayQueue.waitUntilDrained();
    } catch (err) {
      if (turnTokenRef.current === replayTurnId) {
        setErrorMsg(err instanceof Error ? err.message : "Audio playback failed");
      }
    } finally {
      if (activeAudioQueueRef.current === replayQueue) {
        activeAudioQueueRef.current = null;
      }
      if (turnTokenRef.current === replayTurnId) {
        setSpeakingText(null);
        setVoiceState("idle");
      }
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

  function handleToggleHandsFreeLoop(): void {
    setHandsFreeLoop((prev) => {
      const next = !prev;
      if (voiceState === "recording") {
        autoLoopRef.current = next;
      }
      showFeedback(next ? "Hands-free loop ON" : "Single-turn mode");
      return next;
    });
  }

  async function handleCycleLanguageMode(): Promise<void> {
    if (supportedLanguages.length <= 1) return;
    const idx = supportedLanguages.indexOf(settings.languageMode);
    const nextLang = supportedLanguages[(idx + 1) % supportedLanguages.length];
    const next: ServerSettings = { ...settings, languageMode: nextLang };
    setSettings(next);
    setDraftLanguageMode(nextLang);
    await saveSettings(next);
    showFeedback(`Language mode: ${nextLang.toUpperCase()}`);
    addAppLog("info", "language_mode", `Switched to ${nextLang}`);
  }

  function handleOpenModule(mod: HudModuleKey): void {
    setActiveModule(mod);
    if (connected) {
      void refreshOrganizerData(settings.serverUrl, settings.apiKey);
      if (mod === "logs" && logSource === "server") {
        void refreshServerLogs(settings.serverUrl, settings.apiKey);
      } else if (mod === "audit") {
        void refreshAuditLogs(settings.serverUrl, settings.apiKey, auditCategory);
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
            <Pressable style={styles.settingsBtn} onPress={handleOpenSettings}>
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
          languageMode={settings.languageMode}
          supportedLanguages={supportedLanguages}
          handsFreeLoop={handsFreeLoop}
          onToggleVoiceGender={() => void handleToggleVoiceGender()}
          onCycleLanguageMode={() => void handleCycleLanguageMode()}
          onToggleHandsFreeLoop={handleToggleHandsFreeLoop}
          onOpenModule={handleOpenModule}
          onMicPress={() => void handleMicPress()}
          onSendText={(txt) => void handleSendText(txt)}
          onReplay={(entry) => void handleReplay(entry)}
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
        auditItems={auditItems}
        auditSummary={auditSummary}
        auditCategory={auditCategory}
        loadingAudit={loadingAudit}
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
        onChangeAuditCategory={(cat) => {
          setAuditCategory(cat);
          if (connected) {
            void refreshAuditLogs(settings.serverUrl, settings.apiKey, cat);
          }
        }}
        onRefreshAudit={() =>
          void refreshAuditLogs(settings.serverUrl, settings.apiKey, auditCategory)
        }
      />

      <SettingsModal
        visible={settingsOpen}
        draftName={draftName}
        draftUrl={draftUrl}
        draftKey={draftKey}
        draftVoiceGender={draftVoiceGender}
        draftLanguageMode={draftLanguageMode}
        supportedLanguages={supportedLanguages}
        languageNote={languageNote}
        loadingLlm={loadingLlmSettings}
        llmSynced={llmSynced}
        hasServerLlmKey={hasServerLlmKey}
        draftClearLlmKey={draftClearLlmKey}
        draftLlmProvider={draftLlmProvider}
        draftLlmModel={draftLlmModel}
        draftLlmApiKey={draftLlmApiKey}
        draftLlmBaseUrl={draftLlmBaseUrl}
        draftLlmTimeoutS={draftLlmTimeoutS}
        draftLlmMaxTokens={draftLlmMaxTokens}
        draftLlmMemoryTurns={draftLlmMemoryTurns}
        saving={savingSettings}
        clearing={clearingMemory}
        modalError={modalError}
        onChangeName={setDraftName}
        onChangeUrl={handleChangeDraftUrl}
        onChangeKey={handleChangeDraftKey}
        onChangeVoiceGender={setDraftVoiceGender}
        onChangeLanguageMode={setDraftLanguageMode}
        onSyncLlm={() => {
          setModalError(null);
          const targetUrl = draftUrl.trim() || settings.serverUrl;
          const targetKey = draftKey.trim();
          void syncLlmFromServer(targetUrl, targetKey, { showErrorsInModal: true });
        }}
        onChangeLlmProvider={handleChangeLlmProvider}
        onChangeLlmModel={(val) => {
          setDraftLlmModel(val);
          setLlmDirty(true);
        }}
        onChangeLlmApiKey={(val) => {
          setDraftLlmApiKey(val);
          if (val.trim()) {
            setDraftClearLlmKey(false);
          }
          setLlmDirty(true);
        }}
        onToggleClearLlmKey={() => {
          setDraftClearLlmKey((prev) => !prev);
          setDraftLlmApiKey("");
          setLlmDirty(true);
        }}
        onChangeLlmBaseUrl={(val) => {
          setDraftLlmBaseUrl(val);
          setLlmDirty(true);
        }}
        onChangeLlmTimeoutS={(val) => {
          setDraftLlmTimeoutS(val);
          setLlmDirty(true);
        }}
        onChangeLlmMaxTokens={(val) => {
          setDraftLlmMaxTokens(val);
          setLlmDirty(true);
        }}
        onChangeLlmMemoryTurns={(val) => {
          setDraftLlmMemoryTurns(val);
          setLlmDirty(true);
        }}
        onClearMemory={() => void handleClearMemory()}
        onCancel={() => {
          cancelPendingLlmSync();
          restoreLlmDraftsFromSnapshot();
          setModalError(null);
          setSettingsOpen(false);
        }}
        onSave={() => void handleSaveSettings()}
      />
    </SafeAreaView>
  );
}
