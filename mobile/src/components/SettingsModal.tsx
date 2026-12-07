import React from "react";
import {
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  Text,
  TextInput,
  View,
} from "react-native";

import { styles } from "../styles";
import { ALLOWED_LANGUAGE_MODES, type LanguageMode, type LlmProvider, type VoiceGender } from "../types";

const LLM_PROVIDERS: readonly LlmProvider[] = ["none", "ollama", "gemini", "openai", "claude"];

function LlmBrainSection(
  props: Readonly<{
    llmDisabled: boolean;
    loadingLlm: boolean;
    llmSynced: boolean;
    hasServerLlmKey: boolean;
    draftClearLlmKey: boolean;
    draftLlmProvider: LlmProvider;
    draftLlmModel: string;
    draftLlmApiKey: string;
    draftLlmBaseUrl: string;
    draftLlmTimeoutS: string;
    draftLlmMaxTokens: string;
    draftLlmMemoryTurns: string;
    onSyncLlm: () => void;
    onChangeLlmProvider: (val: LlmProvider) => void;
    onChangeLlmModel: (val: string) => void;
    onChangeLlmApiKey: (val: string) => void;
    onToggleClearLlmKey: () => void;
    onChangeLlmBaseUrl: (val: string) => void;
    onChangeLlmTimeoutS: (val: string) => void;
    onChangeLlmMaxTokens: (val: string) => void;
    onChangeLlmMemoryTurns: (val: string) => void;
  }>
) {
  let llmSyncHint = "Not yet synced — will load or apply on Save & Test.";
  if (props.loadingLlm) {
    llmSyncHint = "Loading LLM configuration from backend...";
  } else if (props.llmSynced) {
    llmSyncHint = "Synced with backend (.env updated on Save & Test).";
  }

  let apiKeyPlaceholder = "Required for Gemini / OpenAI / Claude";
  if (props.draftClearLlmKey) {
    apiKeyPlaceholder = "Key will be cleared on save";
  } else if (props.hasServerLlmKey) {
    apiKeyPlaceholder = "Saved on server (enter new to replace)";
  }

  return (
    <>
      <View style={styles.sectionHeaderRow}>
        <Text style={styles.sectionTitle}>AI BRAIN (LLM)</Text>
        <Pressable
          style={[styles.syncBtn, props.llmDisabled && styles.micBusy]}
          onPress={props.onSyncLlm}
          disabled={props.llmDisabled}
        >
          <Text style={styles.syncBtnText}>{props.loadingLlm ? "Syncing..." : "Sync"}</Text>
        </Pressable>
      </View>
      <Text style={styles.hintText}>{llmSyncHint}</Text>

      <Text style={styles.label}>Provider (ASSISTANT_LLM_PROVIDER)</Text>
      <View
        style={[
          styles.subTabRow,
          { paddingHorizontal: 0, paddingTop: 0, gap: 4, marginBottom: 12 },
        ]}
      >
        {LLM_PROVIDERS.map((provider) => (
          <Pressable
            key={provider}
            style={[
              styles.subTabBtn,
              { paddingHorizontal: 2 },
              props.draftLlmProvider === provider && styles.subTabBtnActive,
            ]}
            onPress={() => props.onChangeLlmProvider(provider)}
            disabled={props.llmDisabled}
          >
            <Text
              style={[
                styles.subTabText,
                { fontSize: 10 },
                props.draftLlmProvider === provider && styles.subTabTextActive,
              ]}
              numberOfLines={1}
            >
              {provider.toUpperCase()}
            </Text>
          </Pressable>
        ))}
      </View>

      <Text style={styles.label}>Model (ASSISTANT_LLM_MODEL)</Text>
      <TextInput
        style={styles.input}
        value={props.draftLlmModel}
        onChangeText={props.onChangeLlmModel}
        placeholder="qwen2.5:3b / gemini-2.0-flash / gpt-4o-mini / claude-3-5-haiku-latest"
        placeholderTextColor="#666"
        autoCapitalize="none"
        autoCorrect={false}
        editable={!props.llmDisabled}
      />

      <Text style={styles.label}>LLM API Key (ASSISTANT_LLM_API_KEY)</Text>
      <View style={styles.keyInputRow}>
        <TextInput
          style={[styles.input, styles.keyInputFlex]}
          value={props.draftLlmApiKey}
          onChangeText={props.onChangeLlmApiKey}
          placeholder={apiKeyPlaceholder}
          placeholderTextColor="#666"
          autoCapitalize="none"
          autoCorrect={false}
          secureTextEntry
          editable={!props.llmDisabled}
        />
        {props.hasServerLlmKey ? (
          <Pressable
            style={[
              styles.clearKeyBtn,
              props.draftClearLlmKey && styles.clearKeyBtnActive,
              props.llmDisabled && styles.micBusy,
            ]}
            onPress={props.onToggleClearLlmKey}
            disabled={props.llmDisabled}
          >
            <Text style={styles.clearKeyBtnText}>
              {props.draftClearLlmKey ? "Undo" : "Clear"}
            </Text>
          </Pressable>
        ) : null}
      </View>

      <Text style={styles.label}>Base URL (ASSISTANT_LLM_BASE_URL)</Text>
      <TextInput
        style={styles.input}
        value={props.draftLlmBaseUrl}
        onChangeText={props.onChangeLlmBaseUrl}
        placeholder="http://127.0.0.1:11434"
        placeholderTextColor="#666"
        autoCapitalize="none"
        autoCorrect={false}
        keyboardType="url"
        editable={!props.llmDisabled}
      />

      <View style={styles.inlineInputRow}>
        <View style={styles.inlineInputCol}>
          <Text style={styles.label}>Timeout s (1-120)</Text>
          <TextInput
            style={styles.input}
            value={props.draftLlmTimeoutS}
            onChangeText={props.onChangeLlmTimeoutS}
            placeholder="15"
            placeholderTextColor="#666"
            keyboardType="decimal-pad"
            editable={!props.llmDisabled}
          />
        </View>
        <View style={styles.inlineInputCol}>
          <Text style={styles.label}>Max Tokens (16-2048)</Text>
          <TextInput
            style={styles.input}
            value={props.draftLlmMaxTokens}
            onChangeText={props.onChangeLlmMaxTokens}
            placeholder="256"
            placeholderTextColor="#666"
            keyboardType="number-pad"
            editable={!props.llmDisabled}
          />
        </View>
      </View>

      <Text style={styles.label}>Memory Turns (ASSISTANT_LLM_MEMORY_TURNS, 0-30)</Text>
      <TextInput
        style={styles.input}
        value={props.draftLlmMemoryTurns}
        onChangeText={props.onChangeLlmMemoryTurns}
        placeholder="8"
        placeholderTextColor="#666"
        keyboardType="number-pad"
        editable={!props.llmDisabled}
      />
    </>
  );
}

export function SettingsModal(
  props: Readonly<{
    visible: boolean;
    draftName: string;
    draftUrl: string;
    draftKey: string;
    draftVoiceGender: VoiceGender;
    draftLanguageMode: LanguageMode;
    supportedLanguages: readonly LanguageMode[];
    languageNote: string | null;
    loadingLlm: boolean;
    llmSynced: boolean;
    hasServerLlmKey: boolean;
    draftClearLlmKey: boolean;
    draftLlmProvider: LlmProvider;
    draftLlmModel: string;
    draftLlmApiKey: string;
    draftLlmBaseUrl: string;
    draftLlmTimeoutS: string;
    draftLlmMaxTokens: string;
    draftLlmMemoryTurns: string;
    saving: boolean;
    clearing: boolean;
    modalError: string | null;
    onChangeName: (val: string) => void;
    onChangeUrl: (val: string) => void;
    onChangeKey: (val: string) => void;
    onChangeVoiceGender: (val: VoiceGender) => void;
    onChangeLanguageMode: (val: LanguageMode) => void;
    onSyncLlm: () => void;
    onChangeLlmProvider: (val: LlmProvider) => void;
    onChangeLlmModel: (val: string) => void;
    onChangeLlmApiKey: (val: string) => void;
    onToggleClearLlmKey: () => void;
    onChangeLlmBaseUrl: (val: string) => void;
    onChangeLlmTimeoutS: (val: string) => void;
    onChangeLlmMaxTokens: (val: string) => void;
    onChangeLlmMemoryTurns: (val: string) => void;
    onClearMemory: () => void;
    onCancel: () => void;
    onSave: () => void;
  }>
) {
  const busy = props.saving || props.clearing;
  const llmDisabled = busy || props.loadingLlm;

  return (
    <Modal visible={props.visible} animationType="slide" transparent>
      <KeyboardAvoidingView
        style={styles.modalBackdrop}
        behavior={Platform.OS === "ios" ? "padding" : "height"}
      >
        <View style={styles.modalCard}>
          <Text style={styles.modalTitle}>Assistant & Server Settings</Text>

          {props.modalError ? (
            <View style={[styles.errorBanner, { borderRadius: 8, marginBottom: 12 }]}>
              <Text style={styles.errorText}>{props.modalError}</Text>
            </View>
          ) : null}

          <ScrollView
            style={styles.modalScroll}
            contentContainerStyle={styles.modalScrollContent}
            keyboardShouldPersistTaps="handled"
          >
            <Text style={styles.label}>Backend Server URL</Text>
            <TextInput
              style={styles.input}
              value={props.draftUrl}
              onChangeText={props.onChangeUrl}
              placeholder="https://voice.example.com"
              placeholderTextColor="#666"
              autoCapitalize="none"
              autoCorrect={false}
              keyboardType="url"
              editable={!busy}
            />

            <Text style={styles.label}>Assistant API Key (ASSISTANT_API_KEY)</Text>
            <TextInput
              style={styles.input}
              value={props.draftKey}
              onChangeText={props.onChangeKey}
              placeholder="Optional if unset on server"
              placeholderTextColor="#666"
              autoCapitalize="none"
              autoCorrect={false}
              secureTextEntry
              editable={!busy}
            />

            <Text style={styles.label}>Assistant Name</Text>
            <TextInput
              style={styles.input}
              value={props.draftName}
              onChangeText={props.onChangeName}
              placeholder="e.g. Jarvis, Nova, Buddy"
              placeholderTextColor="#666"
              editable={!busy}
            />

            <Text style={styles.label}>Voice Model</Text>
            <View style={[styles.subTabRow, { paddingHorizontal: 0, paddingTop: 0, marginBottom: 12 }]}>
              {(["male", "female"] as const).map((gender) => (
                <Pressable
                  key={gender}
                  style={[styles.subTabBtn, props.draftVoiceGender === gender && styles.subTabBtnActive]}
                  onPress={() => props.onChangeVoiceGender(gender)}
                  disabled={busy}
                >
                  <Text
                    style={[
                      styles.subTabText,
                      props.draftVoiceGender === gender && styles.subTabTextActive,
                    ]}
                  >
                    {gender === "male" ? "MALE (JARVIS)" : "FEMALE"}
                  </Text>
                </Pressable>
              ))}
            </View>

            <Text style={styles.label}>Language (Based on Active Model)</Text>
            <View
              style={[
                styles.subTabRow,
                { paddingHorizontal: 0, paddingTop: 0, gap: 6, marginBottom: 10 },
              ]}
            >
              {ALLOWED_LANGUAGE_MODES.map((lang) => {
                const supported = props.supportedLanguages.includes(lang);
                const selected = props.draftLanguageMode === lang;
                return (
                  <Pressable
                    key={lang}
                    style={[
                      styles.subTabBtn,
                      selected && styles.subTabBtnActive,
                      !supported && styles.micBusy,
                    ]}
                    onPress={() => props.onChangeLanguageMode(lang)}
                    disabled={busy || !supported}
                  >
                    <Text
                      style={[
                        styles.subTabText,
                        { fontSize: 10 },
                        selected && styles.subTabTextActive,
                      ]}
                      numberOfLines={1}
                    >
                      {lang === "thanglish" ? "THANGLISH" : lang.toUpperCase()}
                    </Text>
                  </Pressable>
                );
              })}
            </View>
            {props.languageNote ? <Text style={styles.hintText}>{props.languageNote}</Text> : null}

            <LlmBrainSection
              llmDisabled={llmDisabled}
              loadingLlm={props.loadingLlm}
              llmSynced={props.llmSynced}
              hasServerLlmKey={props.hasServerLlmKey}
              draftClearLlmKey={props.draftClearLlmKey}
              draftLlmProvider={props.draftLlmProvider}
              draftLlmModel={props.draftLlmModel}
              draftLlmApiKey={props.draftLlmApiKey}
              draftLlmBaseUrl={props.draftLlmBaseUrl}
              draftLlmTimeoutS={props.draftLlmTimeoutS}
              draftLlmMaxTokens={props.draftLlmMaxTokens}
              draftLlmMemoryTurns={props.draftLlmMemoryTurns}
              onSyncLlm={props.onSyncLlm}
              onChangeLlmProvider={props.onChangeLlmProvider}
              onChangeLlmModel={props.onChangeLlmModel}
              onChangeLlmApiKey={props.onChangeLlmApiKey}
              onToggleClearLlmKey={props.onToggleClearLlmKey}
              onChangeLlmBaseUrl={props.onChangeLlmBaseUrl}
              onChangeLlmTimeoutS={props.onChangeLlmTimeoutS}
              onChangeLlmMaxTokens={props.onChangeLlmMaxTokens}
              onChangeLlmMemoryTurns={props.onChangeLlmMemoryTurns}
            />
          </ScrollView>

          <View style={styles.modalActions}>
            <Pressable
              style={[styles.modalBtn, styles.dangerBtn, busy && styles.micBusy]}
              onPress={props.onClearMemory}
              disabled={busy}
            >
              <Text style={styles.modalBtnText}>
                {props.clearing ? "Clearing..." : "Clear Memory"}
              </Text>
            </Pressable>
            <Pressable
              style={[styles.modalBtn, styles.cancelBtn]}
              onPress={props.onCancel}
              disabled={busy}
            >
              <Text style={styles.modalBtnText}>Cancel</Text>
            </Pressable>
            <Pressable
              style={[styles.modalBtn, styles.saveBtn, busy && styles.micBusy]}
              onPress={props.onSave}
              disabled={busy}
            >
              <Text style={styles.modalBtnText}>
                {props.saving ? "Saving..." : "Save & Test"}
              </Text>
            </Pressable>
          </View>
        </View>
      </KeyboardAvoidingView>
    </Modal>
  );
}
