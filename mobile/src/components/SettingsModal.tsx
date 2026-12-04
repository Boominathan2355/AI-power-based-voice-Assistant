import React from "react";
import { Modal, Pressable, Text, TextInput, View } from "react-native";

import { styles } from "../styles";

export function SettingsModal(
  props: Readonly<{
    visible: boolean;
    draftName: string;
    draftUrl: string;
    draftKey: string;
    onChangeName: (val: string) => void;
    onChangeUrl: (val: string) => void;
    onChangeKey: (val: string) => void;
    onClearMemory: () => void;
    onCancel: () => void;
    onSave: () => void;
  }>
) {
  return (
    <Modal visible={props.visible} animationType="slide" transparent>
      <View style={styles.modalBackdrop}>
        <View style={styles.modalCard}>
          <Text style={styles.modalTitle}>Assistant & Server Settings</Text>

          <Text style={styles.label}>Assistant Name</Text>
          <TextInput
            style={styles.input}
            value={props.draftName}
            onChangeText={props.onChangeName}
            placeholder="e.g. Jarvis, Nova, Buddy"
            placeholderTextColor="#666"
          />

          <Text style={styles.label}>Intabox Server URL</Text>
          <TextInput
            style={styles.input}
            value={props.draftUrl}
            onChangeText={props.onChangeUrl}
            placeholder="https://voice.example.com"
            placeholderTextColor="#666"
            autoCapitalize="none"
            autoCorrect={false}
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
          />

          <View style={styles.modalActions}>
            <Pressable style={[styles.modalBtn, styles.dangerBtn]} onPress={props.onClearMemory}>
              <Text style={styles.modalBtnText}>Clear Memory</Text>
            </Pressable>
            <Pressable style={[styles.modalBtn, styles.cancelBtn]} onPress={props.onCancel}>
              <Text style={styles.modalBtnText}>Cancel</Text>
            </Pressable>
            <Pressable style={[styles.modalBtn, styles.saveBtn]} onPress={props.onSave}>
              <Text style={styles.modalBtnText}>Save & Test</Text>
            </Pressable>
          </View>
        </View>
      </View>
    </Modal>
  );
}
