import React from "react";
import { Modal, Pressable, Text, TextInput, View } from "react-native";

import { styles } from "../styles";
import type { VoiceGender } from "../types";

export function SettingsModal(
  props: Readonly<{
    visible: boolean;
    draftName: string;
    draftUrl: string;
    draftKey: string;
    draftVoiceGender: VoiceGender;
    saving: boolean;
    clearing: boolean;
    modalError: string | null;
    onChangeName: (val: string) => void;
    onChangeUrl: (val: string) => void;
    onChangeKey: (val: string) => void;
    onChangeVoiceGender: (val: VoiceGender) => void;
    onClearMemory: () => void;
    onCancel: () => void;
    onSave: () => void;
  }>
) {
  const busy = props.saving || props.clearing;
  return (
    <Modal visible={props.visible} animationType="slide" transparent>
      <View style={styles.modalBackdrop}>
        <View style={styles.modalCard}>
          <Text style={styles.modalTitle}>Assistant & Server Settings</Text>

          {props.modalError ? (
            <View style={[styles.errorBanner, { borderRadius: 8, marginBottom: 12 }]}>
              <Text style={styles.errorText}>{props.modalError}</Text>
            </View>
          ) : null}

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

          <Text style={styles.label}>Intabox Server URL</Text>
          <TextInput
            style={styles.input}
            value={props.draftUrl}
            onChangeText={props.onChangeUrl}
            placeholder="https://voice.example.com"
            placeholderTextColor="#666"
            autoCapitalize="none"
            autoCorrect={false}
            editable={!busy}
          />

          <Text style={styles.label}>API Key (ASSISTANT_API_KEY)</Text>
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
      </View>
    </Modal>
  );
}
