import React, { useEffect, useRef, useState } from "react";
import {
  Animated,
  Easing,
  FlatList,
  Pressable,
  Text,
  TextInput,
  View,
} from "react-native";

import { styles } from "../styles";
import type { ConversationEntry, LanguageMode, VoiceGender } from "../types";

export type VoiceState = "idle" | "recording" | "processing" | "speaking";
export type HudModuleKey = "tasks" | "expenses" | "studio" | "contacts" | "logs" | "audit";

export interface ThinkingStepItem {
  step: string;
  detail: string;
}

function getCoreAppearance(
  voiceState: VoiceState,
  assistantName: string
): { tag: string; label: string; color: string; glow: string } {
  if (voiceState === "recording") {
    return {
      tag: "HUMAN // RX",
      label: "LISTENING",
      color: "#00ff9c",
      glow: "rgba(0, 255, 156, 0.18)",
    };
  }
  if (voiceState === "processing") {
    return {
      tag: "NEURAL // TX",
      label: "TAP TO CANCEL",
      color: "#f59e0b",
      glow: "rgba(245, 158, 11, 0.18)",
    };
  }
  if (voiceState === "speaking") {
    return {
      tag: `${assistantName.toUpperCase()} // TX`,
      label: "INTERRUPT",
      color: "#00e5ff",
      glow: "rgba(0, 229, 255, 0.22)",
    };
  }
  return {
    tag: "STANDBY",
    label: "TAP TO SPEAK",
    color: "#38bdf8",
    glow: "rgba(0, 229, 255, 0.1)",
  };
}

function LiveStreamOverlay(
  props: Readonly<{
    assistantName: string;
    voiceState: VoiceState;
    languageMode: LanguageMode;
    liveTranscript: string | null;
    liveReply: string | null;
    speakingText: string | null;
    thinkingSteps: ThinkingStepItem[];
    streamBytesSent: number;
  }>
) {
  if (props.voiceState === "recording") {
    const kb = (props.streamBytesSent / 1024).toFixed(1);
    return (
      <View style={[styles.hudStreamBox, styles.hudStreamBoxHuman]}>
        <View style={styles.hudStreamHeader}>
          <Text style={[styles.hudStreamTitle, { color: "#00ff9c" }]}>
            &gt; YOU (LIVE STREAM)
          </Text>
          <Text style={styles.hudStreamMeta}>
            {props.streamBytesSent > 0 ? `TX ${kb} KB -> WS` : "VAD 500ms READY"}
          </Text>
        </View>
        <Text style={styles.hudStreamBody}>
          {props.liveTranscript || "Listening... speak naturally, auto-sends on pause."}
        </Text>
      </View>
    );
  }

  if (props.voiceState === "processing") {
    return (
      <View style={[styles.hudStreamBox, styles.hudStreamBoxThink]}>
        <View style={styles.hudStreamHeader}>
          <Text style={[styles.hudStreamTitle, { color: "#fcd34d" }]}>
            &gt; THINKING // LIVE PIPELINE
          </Text>
          <Text style={styles.hudStreamMeta}>
            {props.languageMode === "auto" ? "AUTO-LANG" : props.languageMode.toUpperCase()}
          </Text>
        </View>
        {props.liveTranscript ? (
          <Text style={styles.hudStreamBody}>{props.liveTranscript}</Text>
        ) : null}
        {props.thinkingSteps.length > 0 ? (
          props.thinkingSteps.map((item, idx) => (
            <Text key={`${item.step}-${idx}`} style={styles.hudStepLine}>
              [OK] {item.detail}
            </Text>
          ))
        ) : (
          <Text style={styles.hudStepLine}>[..] ASR_DECODE -&gt; LLM_REASONING...</Text>
        )}
      </View>
    );
  }

  if (props.voiceState === "speaking" || props.liveReply || props.speakingText) {
    const text = props.speakingText || props.liveReply || "";
    return (
      <View style={[styles.hudStreamBox, styles.hudStreamBoxAi]}>
        <View style={styles.hudStreamHeader}>
          <Text style={[styles.hudStreamTitle, { color: "#67e8f9" }]}>
            &gt; {props.assistantName.toUpperCase()} (SPEAKING)
          </Text>
          <Text style={styles.hudStreamMeta}>STREAM TTS</Text>
        </View>
        <Text style={styles.hudStreamBody}>{text}</Text>
      </View>
    );
  }

  return (
    <View style={styles.hudStreamBox}>
      <Text style={[styles.hudStreamMeta, { textAlign: "center" }]}>
        [ TAP CORE TO START VOICE · LANG: {props.languageMode.toUpperCase()} ]
      </Text>
    </View>
  );
}

export function VoiceTab(
  props: Readonly<{
    assistantName: string;
    history: ConversationEntry[];
    voiceState: VoiceState;
    audioLevel: number;
    liveTranscript: string | null;
    liveReply: string | null;
    speakingText: string | null;
    thinkingSteps: ThinkingStepItem[];
    streamBytesSent: number;
    wsConnected: boolean;
    voiceGender: VoiceGender;
    languageMode: LanguageMode;
    supportedLanguages: readonly LanguageMode[];
    handsFreeLoop: boolean;
    onToggleVoiceGender: () => void;
    onCycleLanguageMode: () => void;
    onToggleHandsFreeLoop: () => void;
    onOpenModule: (module: HudModuleKey) => void;
    onMicPress: () => void;
    onSendText: (text: string) => void;
    onReplay: (entry: ConversationEntry) => void;
  }>
) {
  const [draftText, setDraftText] = useState("");
  const spinAnim = useRef(new Animated.Value(0)).current;
  const pulseAnim = useRef(new Animated.Value(1)).current;

  const isBusy = props.voiceState === "processing" || props.voiceState === "speaking";
  const core = getCoreAppearance(props.voiceState, props.assistantName);
  const meterWidthPct = `${Math.round(Math.max(0.06, props.audioLevel) * 100)}%` as const;

  useEffect(() => {
    const duration = props.voiceState === "processing" ? 2600 : 9000;
    const spinLoop = Animated.loop(
      Animated.timing(spinAnim, {
        toValue: 1,
        duration,
        easing: Easing.linear,
        useNativeDriver: true,
      })
    );
    spinLoop.start();
    return () => spinLoop.stop();
  }, [props.voiceState, spinAnim]);

  useEffect(() => {
    const targetScale =
      props.voiceState === "recording" ? 1 + Math.min(0.14, props.audioLevel * 0.16) : 1;
    Animated.spring(pulseAnim, {
      toValue: targetScale,
      useNativeDriver: true,
      speed: 24,
      bounciness: 4,
    }).start();
  }, [props.audioLevel, props.voiceState, pulseAnim]);

  const rotate = spinAnim.interpolate({
    inputRange: [0, 1],
    outputRange: ["0deg", "360deg"],
  });

  function handleSubmit() {
    const clean = draftText.trim();
    if (!clean || isBusy || props.voiceState === "recording") return;
    setDraftText("");
    props.onSendText(clean);
  }

  return (
    <View style={styles.hudRoot}>
      <View style={styles.hudChipRow}>
        {(
          [
            ["tasks", "TASKS"],
            ["expenses", "SPEND"],
            ["studio", "STUDIO"],
            ["contacts", "PEOPLE"],
            ["logs", "LOGS"],
            ["audit", "AUDIT"],
          ] as const
        ).map(([key, label]) => (
          <Pressable
            key={key}
            style={styles.hudChip}
            onPress={() => props.onOpenModule(key)}
          >
            <Text style={styles.hudChipText}>{label}</Text>
          </Pressable>
        ))}
      </View>

      <View style={props.history.length === 0 ? styles.hudCenterStage : undefined}>
        <View style={styles.hudCoreWrap}>
          <Pressable onPress={props.onMicPress}>
            <Animated.View
              style={[
                styles.hudCoreOuter,
                { borderColor: core.color, transform: [{ rotate }, { scale: pulseAnim }] },
              ]}
            >
              <View style={[styles.hudCoreMid, { borderColor: core.color }]}>
                <View
                  style={[
                    styles.hudCoreInner,
                    { borderColor: core.color, backgroundColor: core.glow },
                  ]}
                >
                  <Text style={[styles.hudCoreTag, { color: core.color }]}>{core.tag}</Text>
                  <Text style={styles.hudCoreLabel}>{core.label}</Text>
                </View>
              </View>
            </Animated.View>
          </Pressable>
        </View>

        <LiveStreamOverlay
          assistantName={props.assistantName}
          voiceState={props.voiceState}
          languageMode={props.languageMode}
          liveTranscript={props.liveTranscript}
          liveReply={props.liveReply}
          speakingText={props.speakingText}
          thinkingSteps={props.thinkingSteps}
          streamBytesSent={props.streamBytesSent}
        />
      </View>

      {props.history.length > 0 ? (
        <FlatList
          style={styles.hudHistoryWrap}
          data={props.history}
          keyExtractor={(item) => item.id}
          renderItem={({ item }) => (
            <View style={styles.turnGroup}>
              <View style={styles.userBubble}>
                <Text style={styles.userBubbleLabel}>
                  YOU {"//"} {item.createdAt}
                </Text>
                <Text style={styles.userBubbleText}>{item.transcript}</Text>
              </View>
              <View style={styles.assistantBubble}>
                <View style={styles.cardTop}>
                  <Text style={styles.badge}>
                    {props.assistantName} {"//"} {item.command}
                  </Text>
                </View>
                <Text style={styles.replyText}>{item.reply}</Text>
                {item.audioBase64 || (item.audioChunks && item.audioChunks.length > 0) ? (
                  <Pressable
                    style={styles.replayBtn}
                    onPress={() => props.onReplay(item)}
                  >
                    <Text style={styles.replayText}>REPLAY</Text>
                  </Pressable>
                ) : null}
              </View>
            </View>
          )}
        />
      ) : null}

      <View style={styles.hudFooter}>
        <View style={styles.hudTelemetryLine}>
          <Text style={styles.hudTelemetryText}>
            WS: {props.wsConnected ? "LIVE" : "IDLE"}
          </Text>
          <Pressable
            style={styles.settingsBtn}
            onPress={props.onCycleLanguageMode}
            disabled={props.supportedLanguages.length <= 1}
          >
            <Text style={styles.settingsBtnText}>
              LANG: {props.languageMode.toUpperCase()}
            </Text>
          </Pressable>
          <Pressable
            style={[styles.settingsBtn, props.handsFreeLoop && styles.settingsBtnActive]}
            onPress={props.onToggleHandsFreeLoop}
          >
            <Text style={styles.settingsBtnText}>
              LOOP: {props.handsFreeLoop ? "ON" : "OFF"}
            </Text>
          </Pressable>
          <Pressable style={styles.settingsBtn} onPress={props.onToggleVoiceGender}>
            <Text style={styles.settingsBtnText}>
              VOICE: {props.voiceGender === "male" ? "MALE" : "FEMALE"}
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
            placeholder="> type command or tap core..."
            placeholderTextColor="rgba(103, 232, 249, 0.4)"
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
              {props.voiceState === "processing" ? "..." : "EXEC"}
            </Text>
          </Pressable>
        </View>
      </View>
    </View>
  );
}
