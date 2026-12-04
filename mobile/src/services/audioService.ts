import { Audio, AVPlaybackStatus } from "expo-av";
import * as FileSystem from "expo-file-system";

export async function requestMicPermission(): Promise<boolean> {
  const { granted } = await Audio.requestPermissionsAsync();
  return granted;
}

export async function startRecording(
  onMetering?: (level01: number, meteringDb: number) => void
): Promise<Audio.Recording> {
  await Audio.setAudioModeAsync({
    allowsRecordingIOS: true,
    playsInSilentModeIOS: true,
  });

  const options: Audio.RecordingOptions = {
    ...Audio.RecordingOptionsPresets.HIGH_QUALITY,
    isMeteringEnabled: true,
  };

  const onStatus = onMetering
    ? (status: Audio.RecordingStatus) => {
        if (!status.isRecording || typeof status.metering !== "number") return;
        const db = status.metering;
        const normalized = Math.max(0, Math.min(1, (db + 55) / 50));
        onMetering(normalized, db);
      }
    : undefined;

  const { recording } = await Audio.Recording.createAsync(
    options,
    onStatus,
    onMetering ? 120 : undefined
  );
  return recording;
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

export async function playBase64Wav(audioBase64: string): Promise<void> {
  const cacheDir = FileSystem.cacheDirectory;
  if (!cacheDir) {
    throw new Error("Cache directory unavailable for audio playback");
  }

  const fileUri = `${cacheDir}assistant_reply_${Date.now()}.wav`;
  await FileSystem.writeAsStringAsync(fileUri, audioBase64, {
    encoding: FileSystem.EncodingType.Base64,
  });

  const { sound } = await Audio.Sound.createAsync(
    { uri: fileUri },
    { shouldPlay: true }
  );

  await new Promise<void>((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(safetyTimer);
      void sound.unloadAsync().catch(() => undefined);
      void FileSystem.deleteAsync(fileUri, { idempotent: true }).catch(() => undefined);
      resolve();
    };

    const safetyTimer = setTimeout(finish, 30000);
    sound.setOnPlaybackStatusUpdate((status: AVPlaybackStatus) => {
      if (!status.isLoaded) {
        if (status.error) finish();
        return;
      }
      if (status.didJustFinish) {
        finish();
      }
    });
  });
}
