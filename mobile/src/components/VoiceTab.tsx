import React, { useState } from "react";
import { ActivityIndicator, FlatList, Pressable, Text, TextInput, View } from "react-native";

import { styles } from "../styles";
import type { ConversationEntry, LanguageMode } from "../types";

export type VoiceState = "idle" | "recording" | "processing" | "speaking";

const LANGUAGE_LABELS: Record<LanguageMode, string> = {
  auto: "Auto",
  english: "English",
  tamil: "Tamil",
  thanglish: "Thanglish",
};

function getMicLabel(voiceState: VoiceState, liveMode: boolean): string {
  if (voiceState === "recording") {
    return liveMode ? "Listening Live (Tap to Pause)" : "Tap to Stop";
  }
  if (voiceState === "processing") return "Thinking...";
  if (voiceState === "speaking") return "Speaking...";
  return liveMode ? "Tap to Start Live" : "Tap to Speak";
}

function resolveLiveUserStatus(
  liveTranscript: string | null,
  voiceState: VoiceState,
  audioLevel: number
): string | null {
  if (liveTranscript) return liveTranscript;
  if (voiceState === "recording") {
    return audioLevel > 0.25 ? "Speaking..." : "Listening for your voice...";
  }
  if (voiceState === "processing") return "Transcribing & thinking...";
  return null;
}

function LiveTurnHeader(
  props: Readonly<{ liveUserStatus: string | null; liveReply: string | null }>
) {
  if (!props.liveUserStatus && !props.liveReply) return null;
  return (
    <View style={styles.turnGroup}>
      {props.liveUserStatus ? (
        <View style={styles.userBubble}>
          <Text style={styles.userBubbleLabel}>You (live)</Text>
          <Text style={styles.userBubbleText}>{props.liveUserStatus}</Text>
        </View>
      ) : null}
      {props.liveReply ? (
        <View style={styles.assistantBubble}>
          <Text style={styles.badge}>LIVE REPLY</Text>
          <Text style={[styles.replyText, { marginTop: 4 }]}>{props.liveReply}</Text>
        </View>
      ) : null}
    </View>
  );
}

export function VoiceTab(
  props: Readonly<{
    assistantName: string;
    history: ConversationEntry[];
    voiceState: VoiceState;
    liveMode: boolean;
    audioLevel: number;
    liveTranscript: string | null;
  liveReply: string | null;
  speakingText: string | null;
    allowedLanguages: readonly LanguageMode[];
    languageMode: LanguageMode;
    onSelectLanguage: (mode: LanguageMode) => void;
    onToggleLiveMode: () => void;
    onMicPress: () => void;
    onSendText: (text: string) => void;
    onReplay: (audioBase64: string, replyText: string) => void;
  }>
) {
  const [draftText, setDraftText] = useState("");
  const isBusy = props.voiceState === "processing" || props.voiceState === "speaking";

  function handleSubmit() {
    const clean = draftText.trim();
    if (!clean || isBusy || props.voiceState === "recording") return;
    setDraftText("");
    props.onSendText(clean);
  }

  const meterWidthPct = `${Math.round(Math.max(0.06, props.audioLevel) * 100)}%` as const;
  const liveUserStatus = resolveLiveUserStatus(
    props.liveTranscript,
    props.voiceState,
    props.audioLevel
  );

  return (
    <>
      <FlatList
        data={props.history}
        keyExtractor={(item) => item.id}
        contentContainerStyle={styles.listContent}
        ListHeaderComponent={
          <LiveTurnHeader liveUserStatus={liveUserStatus} liveReply={props.liveReply} />
        }
        ListEmptyComponent={
          <View style={styles.emptyState}>
            <Text style={styles.emptyTitle}>Ready to listen</Text>
            <Text style={styles.emptyText}>
              Turn on Live Mode for hands-free speaking (auto-sends when you pause), or tap the mic.
            </Text>
          </View>
        }
        renderItem={({ item }) => (
          <View style={styles.turnGroup}>
            <View style={styles.userBubble}>
              <Text style={styles.userBubbleLabel}>You spoke</Text>
              <Text style={styles.userBubbleText}>{item.transcript}</Text>
            </View>
            <View style={styles.assistantBubble}>
              <View style={styles.cardTop}>
                <Text style={styles.badge}>{item.command}</Text>
                <Text style={styles.timestamp}>{item.createdAt}</Text>
              </View>
              <Text style={styles.replyText}>{item.reply}</Text>
              {item.audioBase64 ? (
                <Pressable
                  style={styles.replayBtn}
                  onPress={() => props.onReplay(item.audioBase64!, item.reply)}
                >
                  <Text style={styles.replayText}>Replay Audio</Text>
                </Pressable>
              ) : null}
            </View>
          </View>
        )}
      />

      {props.voiceState === "speaking" && props.speakingText ? (
        <View style={styles.liveBanner}>
          <Text style={styles.liveBannerLabel}>{props.assistantName} is speaking</Text>
          <Text style={styles.liveBannerText}>{props.speakingText}</Text>
        </View>
      ) : null}

      <View style={styles.micFooter}>
        <View style={styles.liveRow}>
          {props.allowedLanguages.map((mode) => (
            <Pressable
              key={mode}
              style={[
                styles.liveToggle,
                { flex: 1, alignItems: "center", paddingHorizontal: 4 },
                props.languageMode === mode && styles.liveToggleOn,
              ]}
              onPress={() => props.onSelectLanguage(mode)}
            >
              <Text style={styles.liveToggleText} numberOfLines={1}>
                {LANGUAGE_LABELS[mode]}
              </Text>
            </Pressable>
          ))}
        </View>

        <View style={styles.liveRow}>
          <Pressable
            style={[styles.liveToggle, props.liveMode && styles.liveToggleOn]}
            onPress={props.onToggleLiveMode}
          >
            <Text style={styles.liveToggleText}>
              {props.liveMode ? "Live: ON" : "Live: OFF"}
            </Text>
          </Pressable>
          <View style={styles.meterTrack}>
            <View
              style={[
                styles.meterFill,
                { width: props.voiceState === "recording" ? meterWidthPct : "0%" },
              ]}
            />
          </View>
        </View>

        <View style={styles.composerRow}>
          <TextInput
            style={styles.composerInput}
            value={draftText}
            onChangeText={setDraftText}
            placeholder="Or type a command / question..."
            placeholderTextColor="#6e7681"
            returnKeyType="send"
            onSubmitEditing={handleSubmit}
            editable={!isBusy && props.voiceState !== "recording"}
          />
          <Pressable
            style={[styles.sendBtn, (!draftText.trim() || isBusy) && styles.micBusy]}
            onPress={handleSubmit}
            disabled={!draftText.trim() || isBusy || props.voiceState === "recording"}
          >
            <Text style={styles.modalBtnText}>
              {props.voiceState === "processing" ? "Sending..." : "Send"}
            </Text>
          </Pressable>
        </View>

        <Pressable
          style={[
            styles.micButton,
            props.voiceState === "recording" && styles.micRecording,
            isBusy && styles.micBusy,
          ]}
          onPress={props.onMicPress}
          disabled={isBusy}
        >
          {props.voiceState === "processing" ? (
            <ActivityIndicator color="#fff" size="small" />
          ) : null}
          <Text style={styles.micText}>{getMicLabel(props.voiceState, props.liveMode)}</Text>
        </Pressable>
      </View>
    </>
  );
}
