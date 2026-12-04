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
  fetchTodos,
  sendTextTurn,
  sendVoiceTurn,
  toggleReminder,
  toggleTodo,
  upsertContact,
} from "./src/services/assistantApi";
import {
  playBase64Wav,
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
  type ReminderItem,
  type ServerSettings,
  type TodoItem,
} from "./src/types";

type TabName = "voice" | "todos" | "reminders" | "expenses" | "studio" | "contacts";
const SESSION_ID = "mobile-default";
const TABS: { key: TabName; label: string }[] = [
  { key: "voice", label: "Voice" },
  { key: "todos", label: "Todos" },
  { key: "reminders", label: "Remind" },
  { key: "expenses", label: "Spend" },
  { key: "studio", label: "Studio" },
  { key: "contacts", label: "People" },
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

  const [connected, setConnected] = useState<boolean | null>(null);
  const [allowedLanguages, setAllowedLanguages] = useState<readonly LanguageMode[]>(
    ALLOWED_LANGUAGE_MODES
  );
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [liveMode, setLiveMode] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [speakingText, setSpeakingText] = useState<string | null>(null);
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
  const [activeTimer, setActiveTimer] = useState<{
    remaining: number;
    label: string;
    notificationId?: string | null;
  } | null>(null);

  const recordingRef = useRef<Audio.Recording | null>(null);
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
      return true;
    } catch (err) {
      setConnected(false);
      setErrorMsg(err instanceof Error ? err.message : "Could not reach server /health");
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

  async function handleSaveSettings(): Promise<void> {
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
    } else {
      setErrorMsg("Saved, but could not reach /health on that server URL.");
    }
  }

  async function handleClearMemory(): Promise<void> {
    try {
      await clearSessionMemory(settings.serverUrl, settings.apiKey, SESSION_ID);
      setHistory([]);
      Alert.alert("Memory Cleared", "Conversation history has been reset.");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to clear memory");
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

  async function beginListening(): Promise<void> {
    if (!isConfiguredServerUrl(settings.serverUrl)) {
      setSettingsOpen(true);
      return;
    }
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

    if (recordingRef.current) {
      try {
        await stopRecording(recordingRef.current);
      } catch {
        // Ignore cleanup of stale recording
      }
      recordingRef.current = null;
    }

    try {
      recordingRef.current = await startRecording((level01, db) => {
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
      setVoiceState("recording");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start recording");
    }
  }

  async function submitRecordedTurn(activeRecording: Audio.Recording): Promise<void> {
    setAudioLevel(0);
    setVoiceState("processing");
    let openedExternalApp = false;
    try {
      const audioUri = await stopRecording(activeRecording);
      const result = await sendVoiceTurn({
        serverUrl: settings.serverUrl,
        apiKey: settings.apiKey,
        audioUri,
        sessionId: SESSION_ID,
        languageMode: settings.languageMode,
      });
      const actionsList = resolveActionsList(result);
      openedExternalApp = actionsList.some((a) =>
        ["call", "whatsapp", "sms", "navigate"].includes(a.type)
      );
      await applyTurnResult(result);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Voice turn failed");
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
      setErrorMsg(err instanceof Error ? err.message : "Text turn failed");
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
  }

  async function runOrganizerAction(action: () => Promise<void>, errorFallback: string): Promise<void> {
    try {
      await action();
      await refreshOrganizerData(settings.serverUrl, settings.apiKey);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : errorFallback);
    }
  }

  function renderActiveTab() {
    if (tab === "todos") {
      return (
        <TodosTab
          todos={todos}
          newTodo={newTodo}
          onChangeNewTodo={setNewTodo}
          onAdd={() => {
            if (!newTodo.trim()) return;
            void runOrganizerAction(async () => {
              await createTodo(settings.serverUrl, settings.apiKey, newTodo.trim());
              setNewTodo("");
            }, "Could not add to-do");
          }}
          onToggle={(item) =>
            void runOrganizerAction(
              () => toggleTodo(settings.serverUrl, settings.apiKey, item.id, !item.done).then(() => undefined),
              "Could not update to-do"
            )
          }
          onDelete={(id) =>
            void runOrganizerAction(
              () => deleteTodo(settings.serverUrl, settings.apiKey, id).then(() => undefined),
              "Could not delete to-do"
            )
          }
        />
      );
    }
    if (tab === "reminders") {
      return (
        <RemindersTab
          reminders={reminders}
          onToggle={(item) =>
            void runOrganizerAction(
              () =>
                toggleReminder(settings.serverUrl, settings.apiKey, item.id, !item.done).then(
                  () => undefined
                ),
              "Could not update reminder"
            )
          }
          onDelete={(id) =>
            void runOrganizerAction(
              () => deleteReminder(settings.serverUrl, settings.apiKey, id).then(() => undefined),
              "Could not delete reminder"
            )
          }
        />
      );
    }
    if (tab === "expenses") {
      return (
        <ExpensesTab
          expenses={expenses}
          amount={expenseAmount}
          description={expenseDesc}
          onChangeAmount={setExpenseAmount}
          onChangeDescription={setExpenseDesc}
          onAdd={() => {
            const num = Number.parseFloat(expenseAmount);
            if (!Number.isFinite(num) || num <= 0 || !expenseDesc.trim()) return;
            void runOrganizerAction(async () => {
              await createExpense(settings.serverUrl, settings.apiKey, num, expenseDesc.trim());
              setExpenseAmount("");
              setExpenseDesc("");
            }, "Could not add expense");
          }}
          onDelete={(id) =>
            void runOrganizerAction(
              () => deleteExpense(settings.serverUrl, settings.apiKey, id).then(() => undefined),
              "Could not delete expense"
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
          onChangeFilter={setStudioFilter}
          onDelete={(id) =>
            void runOrganizerAction(
              () => deleteCreation(settings.serverUrl, settings.apiKey, id).then(() => undefined),
              "Could not delete item"
            )
          }
        />
      );
    }
    if (tab === "contacts") {
      return (
        <ContactsTab
          contacts={contacts}
          contactName={contactName}
          contactPhone={contactPhone}
          onChangeName={setContactName}
          onChangePhone={setContactPhone}
          onSave={() => {
            if (!contactName.trim() || !contactPhone.trim()) return;
            void runOrganizerAction(async () => {
              await upsertContact(
                settings.serverUrl,
                settings.apiKey,
                contactName.trim(),
                contactPhone.trim()
              );
              setContactName("");
              setContactPhone("");
            }, "Could not save contact");
          }}
          onDelete={(id) =>
            void runOrganizerAction(
              () => deleteContact(settings.serverUrl, settings.apiKey, id).then(() => undefined),
              "Could not delete contact"
            )
          }
        />
      );
    }
    return (
      <VoiceTab
        assistantName={settings.assistantName}
        history={history}
        voiceState={voiceState}
        liveMode={liveMode}
        audioLevel={audioLevel}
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
          {TABS.map(({ key, label }) => (
            <Pressable
              key={key}
              style={[styles.tabBtn, tab === key && styles.tabBtnActive]}
              onPress={() => {
                setTab(key);
                if (connected) {
                  void refreshOrganizerData(settings.serverUrl, settings.apiKey);
                }
              }}
            >
              <Text
                numberOfLines={1}
                style={[styles.tabText, tab === key && styles.tabTextActive]}
              >
                {label}
              </Text>
            </Pressable>
          ))}
        </View>
      </KeyboardAvoidingView>

      <SettingsModal
        visible={settingsOpen}
        draftName={draftName}
        draftUrl={draftUrl}
        draftKey={draftKey}
        onChangeName={setDraftName}
        onChangeUrl={setDraftUrl}
        onChangeKey={setDraftKey}
        onClearMemory={() => void handleClearMemory()}
        onCancel={() => setSettingsOpen(false)}
        onSave={() => void handleSaveSettings()}
      />
    </SafeAreaView>
  );
}
