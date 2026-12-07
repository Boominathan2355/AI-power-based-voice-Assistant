import { Audio, AVPlaybackStatus } from "expo-av";
import * as FileSystem from "expo-file-system";

let activePlaybackStop: (() => void) | null = null;
let playbackSeq = 0;

function withTimeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`${label} timed out`)), ms);
    promise.then(
      (val) => {
        clearTimeout(timer);
        resolve(val);
      },
      (err) => {
        clearTimeout(timer);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    );
  });
}

export async function requestMicPermission(): Promise<boolean> {
  const existing = await withTimeout(
    Audio.getPermissionsAsync(),
    5000,
    "Microphone permission check"
  );
  if (existing.granted) {
    return true;
  }
  const requested = await withTimeout(
    Audio.requestPermissionsAsync(),
    10000,
    "Microphone permission prompt"
  );
  return requested.granted;
}

export interface StartedRecording {
  recording: Audio.Recording;
  isStreamableAac: boolean;
}

async function prepareAndStartRecording(
  options: Audio.RecordingOptions,
  onStatus?: (status: Audio.RecordingStatus) => void,
  intervalMs?: number
): Promise<Audio.Recording> {
  const recording = new Audio.Recording();
  if (onStatus) {
    recording.setOnRecordingStatusUpdate(onStatus);
    if (intervalMs) {
      recording.setProgressUpdateInterval(intervalMs);
    }
  }
  try {
    await withTimeout(recording.prepareToRecordAsync(options), 5000, "Microphone prepare");
    await withTimeout(recording.startAsync(), 5000, "Microphone start");
    return recording;
  } catch (err) {
    await recording.stopAndUnloadAsync().catch(() => undefined);
    throw err;
  }
}

export async function startRecording(
  onMetering?: (level01: number, meteringDb: number) => void
): Promise<StartedRecording> {
  await Audio.setAudioModeAsync({
    allowsRecordingIOS: true,
    playsInSilentModeIOS: true,
    shouldDuckAndroid: true,
    playThroughEarpieceAndroid: false,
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
    const recording = await prepareAndStartRecording(aacOptions, onStatus, intervalMs);
    return { recording, isStreamableAac: true };
  } catch {
    const fallbackOptions: Audio.RecordingOptions = {
      ...Audio.RecordingOptionsPresets.HIGH_QUALITY,
      isMeteringEnabled: true,
    };
    const recording = await prepareAndStartRecording(fallbackOptions, onStatus, intervalMs);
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

  const fileUri = `${cacheDir}assistant_reply_${Date.now()}_${++playbackSeq}.wav`;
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
      if (activePlaybackStop === finish) {
        activePlaybackStop = null;
      }
      if (soundRef) {
        void soundRef.unloadAsync().catch(() => undefined);
      }
      void FileSystem.deleteAsync(fileUri, { idempotent: true }).catch(() => undefined);
      resolve();
    };
    activePlaybackStop = finish;

    const safetyTimer = setTimeout(finish, 120000);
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

export async function stopPlayback(): Promise<void> {
  const stop = activePlaybackStop;
  activePlaybackStop = null;
  stop?.();
}

export interface AudioChunkQueue {
  enqueue: (audioBase64: string) => void;
  waitUntilDrained: () => Promise<void>;
  stopAll: () => void;
}

export function createAudioChunkQueue(): AudioChunkQueue {
  const queue: string[] = [];
  let running = false;
  let stopped = false;
  let drainResolvers: Array<() => void> = [];

  const notifyDrain = () => {
    const pending = drainResolvers;
    drainResolvers = [];
    for (const resolve of pending) {
      resolve();
    }
  };

  const pump = async () => {
    if (running) return;
    running = true;
    try {
      while (!stopped && queue.length > 0) {
        const nextB64 = queue.shift();
        if (nextB64) {
          await playBase64Wav(nextB64).catch(() => undefined);
        }
      }
    } finally {
      running = false;
      if (stopped || queue.length === 0) {
        notifyDrain();
      }
    }
  };

  return {
    enqueue(audioBase64: string) {
      if (stopped || !audioBase64) return;
      queue.push(audioBase64);
      void pump();
    },
    waitUntilDrained() {
      if (stopped || (!running && queue.length === 0)) {
        return Promise.resolve();
      }
      return new Promise<void>((resolve) => {
        drainResolvers.push(resolve);
      });
    },
    stopAll() {
      stopped = true;
      queue.length = 0;
      void stopPlayback();
      notifyDrain();
    },
  };
}
