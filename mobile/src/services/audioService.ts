import { Audio, AVPlaybackStatus } from "expo-av";
import * as FileSystem from "expo-file-system";

export async function requestMicPermission(): Promise<boolean> {
  const { granted } = await Audio.requestPermissionsAsync();
  return granted;
}

export interface StartedRecording {
  recording: Audio.Recording;
  isStreamableAac: boolean;
}

export async function startRecording(
  onMetering?: (level01: number, meteringDb: number) => void
): Promise<StartedRecording> {
  await Audio.setAudioModeAsync({
    allowsRecordingIOS: true,
    playsInSilentModeIOS: true,
  });

  const onStatus = onMetering
    ? (status: Audio.RecordingStatus) => {
        if (!status.isRecording || typeof status.metering !== "number") return;
        const db = status.metering;
        const normalized = Math.max(0, Math.min(1, (db + 55) / 50));
        onMetering(normalized, db);
      }
    : undefined;

  const intervalMs = onMetering ? 120 : undefined;
  const aacOptions: Audio.RecordingOptions = {
    ...Audio.RecordingOptionsPresets.HIGH_QUALITY,
    isMeteringEnabled: true,
    android: {
      extension: ".aac",
      outputFormat: Audio.AndroidOutputFormat.AAC_ADTS,
      audioEncoder: Audio.AndroidAudioEncoder.AAC,
      sampleRate: 44100,
      numberOfChannels: 1,
      bitRate: 64000,
    },
  };

  try {
    const { recording } = await Audio.Recording.createAsync(aacOptions, onStatus, intervalMs);
    return { recording, isStreamableAac: true };
  } catch {
    const fallbackOptions: Audio.RecordingOptions = {
      ...Audio.RecordingOptionsPresets.HIGH_QUALITY,
      isMeteringEnabled: true,
    };
    const { recording } = await Audio.Recording.createAsync(
      fallbackOptions,
      onStatus,
      intervalMs
    );
    return { recording, isStreamableAac: false };
  }
}

export async function stopRecording(recording: Audio.Recording): Promise<string> {
  try {
    await recording.stopAndUnloadAsync();
  } finally {
    await Audio.setAudioModeAsync({
      allowsRecordingIOS: false,
      playsInSilentModeIOS: true,
    });
  }

  const uri = recording.getURI();
  if (!uri) {
    throw new Error("Recorded audio URI was empty");
  }
  return uri;
}

export async function readRecordingChunk(
  uri: string,
  offset: number
): Promise<{ base64: string; nextOffset: number } | null> {
  const info = await FileSystem.getInfoAsync(uri);
  if (!info.exists || typeof info.size !== "number" || info.size <= offset) {
    return null;
  }
  const length = info.size - offset;
  const base64 = await FileSystem.readAsStringAsync(uri, {
    encoding: FileSystem.EncodingType.Base64,
    position: offset,
    length,
  });
  return { base64, nextOffset: info.size };
}

export async function playBase64Wav(audioBase64: string): Promise<void> {
  const cacheDir = FileSystem.cacheDirectory;
  if (!cacheDir) {
    throw new Error("Cache directory unavailable for audio playback");
  }

  const fileUri = `${cacheDir}assistant_reply_${Date.now()}.wav`;
  await FileSystem.writeAsStringAsync(fileUri, audioBase64, {
    encoding: FileSystem.EncodingType.Base64,
  });

  let soundRef: Audio.Sound | null = null;

  await new Promise<void>((resolve, reject) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(safetyTimer);
      if (soundRef) {
        void soundRef.unloadAsync().catch(() => undefined);
      }
      void FileSystem.deleteAsync(fileUri, { idempotent: true }).catch(() => undefined);
      resolve();
    };

    const safetyTimer = setTimeout(finish, 15000);
    const onStatus = (status: AVPlaybackStatus) => {
      if (!status.isLoaded) {
        if (status.error) finish();
        return;
      }
      if (status.didJustFinish) {
        finish();
      }
    };

    void Audio.Sound.createAsync({ uri: fileUri }, { shouldPlay: true }, onStatus)
      .then(({ sound }) => {
        soundRef = sound;
        if (settled) {
          void sound.unloadAsync().catch(() => undefined);
        }
      })
      .catch((err) => {
        clearTimeout(safetyTimer);
        void FileSystem.deleteAsync(fileUri, { idempotent: true }).catch(() => undefined);
        if (!settled) {
          settled = true;
          reject(err instanceof Error ? err : new Error("Audio playback failed"));
        }
      });
  });
}
