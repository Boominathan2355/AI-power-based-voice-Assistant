import React, { useState } from "react";
import { ActivityIndicator, FlatList, Pressable, Text, TextInput, View } from "react-native";

import { styles } from "../styles";
import type { ConversationEntry } from "../types";

export type VoiceState = "idle" | "recording" | "processing" | "speaking";

function getMicLabel(voiceState: VoiceState): string {
  if (voiceState === "recording") return "Tap to Stop";
  if (voiceState === "processing") return "Thinking...";
  if (voiceState === "speaking") return "Speaking...";
  return "Tap to Speak";
}

export function VoiceTab(
  props: Readonly<{
    history: ConversationEntry[];
    voiceState: VoiceState;
    onMicPress: () => void;
    onSendText: (text: string) => void;
    onReplay: (audioBase64: string) => void;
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

  return (
    <>
      <FlatList
        data={props.history}
        keyExtractor={(item) => item.id}
        contentContainerStyle={styles.listContent}
        ListEmptyComponent={
          <View style={styles.emptyState}>
            <Text style={styles.emptyTitle}>Ready to listen</Text>
            <Text style={styles.emptyText}>
              Tap the mic to speak, or type below. Your spoken words appear on the right and replies on the left.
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
                  onPress={() => props.onReplay(item.audioBase64!)}
                >
                  <Text style={styles.replayText}>Replay Audio</Text>
                </Pressable>
              ) : null}
            </View>
          </View>
        )}
      />

      <View style={styles.micFooter}>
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
            <Text style={styles.modalBtnText}>Send</Text>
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
          <Text style={styles.micText}>{getMicLabel(props.voiceState)}</Text>
        </Pressable>
      </View>
    </>
  );
}
