import React from "react";
import { ActivityIndicator, FlatList, Pressable, Text, View } from "react-native";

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
    onReplay: (audioBase64: string) => void;
  }>
) {
  const isBusy = props.voiceState === "processing" || props.voiceState === "speaking";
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
              Try: &quot;Call Mom&quot;, &quot;Remind me at 8 PM to take medicine&quot;,
              &quot;Write a story about space&quot;, or ask any question.
            </Text>
          </View>
        }
        renderItem={({ item }) => (
          <View style={styles.card}>
            <View style={styles.cardTop}>
              <Text style={styles.badge}>{item.command}</Text>
              <Text style={styles.timestamp}>{item.createdAt}</Text>
            </View>
            <Text style={styles.userText}>You: {item.transcript}</Text>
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
        )}
      />

      <View style={styles.micFooter}>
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
