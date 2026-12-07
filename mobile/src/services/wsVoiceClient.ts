import * as FileSystem from "expo-file-system";
import type { AssistantAction, TurnResponse } from "../types";

export interface WsTurnCallbacks {
  onStage?: (stage: "transcribing" | "thinking") => void;
  onThinkingStep?: (step: string, detail: string) => void;
  onPartialTranscript?: (transcript: string, language: string) => void;
  onTranscript?: (transcript: string, language: string) => void;
  onReply?: (payload: {
    command: string;
    reply: string;
    action: AssistantAction | null;
    actions: AssistantAction[];
  }) => void;
  onAudioChunk?: (audioBase64: string, text: string, index: number) => void;
}

export interface PersistentWsClient {
  isConnected: () => boolean;
  connect: () => Promise<void>;
  startStream: (params: {
    filename: string;
    sessionId: string;
    languageMode: string;
    voiceGender?: "male" | "female";
    callbacks?: WsTurnCallbacks;
  }) => Promise<void>;
  sendChunk: (audioBase64: string) => void;
  finishStream: (finalAudioBase64?: string) => Promise<TurnResponse>;
  sendFileTurn: (params: {
    audioUri: string;
    sessionId: string;
    languageMode: string;
    voiceGender?: "male" | "female";
    callbacks?: WsTurnCallbacks;
  }) => Promise<TurnResponse>;
  abortTurn: () => void;
  close: () => void;
}

interface WsAccumulator {
  transcript: string;
  language: string;
  command: string;
  reply: string;
  action: AssistantAction | null;
  actions: AssistantAction[];
  firstChunkAudio: string | null;
  chunkCount: number;
}

function emptyAccumulator(): WsAccumulator {
  return {
    transcript: "",
    language: "en",
    command: "unmatched",
    reply: "",
    action: null,
    actions: [],
    firstChunkAudio: null,
    chunkCount: 0,
  };
}

function readStr(value: unknown, fallback = ""): string {
  return typeof value === "string" && value.length > 0 ? value : fallback;
}

function toWebSocketUrl(serverUrl: string, apiKey: string): string {
  let base = serverUrl.trim();
  while (base.endsWith("/")) {
    base = base.slice(0, -1);
  }
  let wsBase = `wss://${base}`;
  if (base.startsWith("https://")) {
    wsBase = `wss://${base.slice("https://".length)}`;
  } else if (base.startsWith("http://")) {
    wsBase = `ws://${base.slice("http://".length)}`;
  }

  const key = apiKey.trim();
  return key
    ? `${wsBase}/api/v1/ws/turn?api_key=${encodeURIComponent(key)}`
    : `${wsBase}/api/v1/ws/turn`;
}

function parseWsJson(
  rawEventData: unknown,
  onError: (err: Error) => void
): Record<string, unknown> | null {
  try {
    const raw = typeof rawEventData === "string" ? rawEventData : "{}";
    return JSON.parse(raw) as Record<string, unknown>;
  } catch (err) {
    onError(err instanceof Error ? err : new Error("Invalid WebSocket payload"));
    return null;
  }
}

function handleMediaEvent(
  msgType: string,
  msg: Record<string, unknown>,
  acc: WsAccumulator,
  callbacks: WsTurnCallbacks | undefined,
  onComplete: (result: TurnResponse) => void
): boolean {
  if (msgType === "audio_chunk") {
    const chunkB64 = readStr(msg.audio_base64);
    if (chunkB64) {
      acc.chunkCount += 1;
      acc.firstChunkAudio ??= chunkB64;
      const idx = typeof msg.index === "number" ? msg.index : 0;
      callbacks?.onAudioChunk?.(chunkB64, readStr(msg.text), idx);
    }
    return true;
  }
  if (msgType === "audio") {
    let finalAudio: string | null = null;
    if (typeof msg.audio_base64 === "string") {
      finalAudio = msg.audio_base64;
    } else if (acc.chunkCount === 1) {
      finalAudio = acc.firstChunkAudio;
    }
    onComplete({
      transcript: acc.transcript,
      language: acc.language,
      command: acc.command,
      reply: acc.reply,
      action: acc.action,
      actions: acc.actions,
      audio_base64: finalAudio,
    });
    return true;
  }
  return false;
}

function processWsEvent(
  rawEventData: unknown,
  acc: WsAccumulator,
  callbacks: WsTurnCallbacks | undefined,
  onComplete: (result: TurnResponse) => void,
  onError: (err: Error) => void
): void {
  const msg = parseWsJson(rawEventData, onError);
  if (!msg) return;

  const msgType = readStr(msg.type);
  if (msgType === "pong") return;
  if (msgType === "status") {
    if (msg.stage === "transcribing" || msg.stage === "thinking") {
      callbacks?.onStage?.(msg.stage);
    }
    return;
  }
  if (msgType === "thinking_step") {
    callbacks?.onThinkingStep?.(readStr(msg.step), readStr(msg.detail));
    return;
  }
  if (msgType === "partial_transcript") {
    callbacks?.onPartialTranscript?.(readStr(msg.transcript), readStr(msg.language, "en"));
    return;
  }
  if (msgType === "transcript") {
    acc.transcript = readStr(msg.transcript);
    acc.language = readStr(msg.language, "en");
    callbacks?.onTranscript?.(acc.transcript, acc.language);
    return;
  }
  if (msgType === "reply") {
    acc.command = readStr(msg.command, "unmatched");
    acc.reply = readStr(msg.reply);
    acc.action = (msg.action as AssistantAction | null) ?? null;
    acc.actions = Array.isArray(msg.actions) ? (msg.actions as AssistantAction[]) : [];
    callbacks?.onReply?.({
      command: acc.command,
      reply: acc.reply,
      action: acc.action,
      actions: acc.actions,
    });
    return;
  }
  if (handleMediaEvent(msgType, msg, acc, callbacks, onComplete)) return;
  if (msgType === "error") {
    onError(new Error(readStr(msg.detail, "WebSocket turn error")));
  }
}

export function createPersistentWsClient(serverUrl: string, apiKey: string): PersistentWsClient {
  const wsUrl = toWebSocketUrl(serverUrl, apiKey);
  let ws: WebSocket | null = null;
  let closedByOwner = false;
  let connectPromise: Promise<void> | null = null;
  let pingTimer: ReturnType<typeof setInterval> | null = null;

  let activeCallbacks: WsTurnCallbacks | undefined;
  let acc = emptyAccumulator();
  let turnResolve: ((value: TurnResponse) => void) | null = null;
  let turnReject: ((reason: Error) => void) | null = null;
  let turnTimeout: ReturnType<typeof setTimeout> | null = null;

  const clearTurnWaiters = () => {
    if (turnTimeout) {
      clearTimeout(turnTimeout);
      turnTimeout = null;
    }
    turnResolve = null;
    turnReject = null;
  };

  const failActiveTurn = (err: Error) => {
    const rej = turnReject;
    clearTurnWaiters();
    rej?.(err);
  };

  const stopPing = () => {
    if (pingTimer) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
  };

  const connect = (): Promise<void> => {
    if (ws?.readyState === WebSocket.OPEN) {
      return Promise.resolve();
    }
    if (connectPromise) {
      return connectPromise;
    }

    connectPromise = new Promise<void>((resolve, reject) => {
      const socket = new WebSocket(wsUrl);
      let opened = false;
      ws = socket;

      const timer = setTimeout(() => {
        if (!opened) {
          socket.close();
          connectPromise = null;
          reject(new Error("WebSocket connect timed out"));
        }
      }, 6000);

      socket.onopen = () => {
        opened = true;
        clearTimeout(timer);
        connectPromise = null;
        stopPing();
        pingTimer = setInterval(() => {
          if (socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: "ping" }));
          }
        }, 25000);
        resolve();
      };

      socket.onerror = () => {
        clearTimeout(timer);
        if (!opened) {
          connectPromise = null;
          reject(new Error("WebSocket connection failed"));
        }
        failActiveTurn(new Error("WebSocket error"));
      };

      socket.onclose = (ev) => {
        clearTimeout(timer);
        stopPing();
        if (ws === socket) {
          ws = null;
        }
        connectPromise = null;
        const msg = ev.code === 4401 ? "Unauthorized (API key)" : "WebSocket closed";
        if (!opened) {
          reject(new Error(msg));
        }
        failActiveTurn(new Error(msg));
      };

      socket.onmessage = (event) => {
        processWsEvent(
          event.data,
          acc,
          activeCallbacks,
          (result) => {
            const res = turnResolve;
            clearTurnWaiters();
            res?.(result);
          },
          failActiveTurn
        );
      };
    });

    return connectPromise;
  };

  const sendJson = (payload: Record<string, unknown>) => {
    if (ws?.readyState !== WebSocket.OPEN) {
      throw new Error("WebSocket is not connected");
    }
    ws.send(JSON.stringify(payload));
  };

  const awaitTurnCompletion = () =>
    new Promise<TurnResponse>((resolve, reject) => {
      clearTurnWaiters();
      turnResolve = resolve;
      turnReject = reject;
      turnTimeout = setTimeout(() => failActiveTurn(new Error("WebSocket turn timed out")), 30000);
    });

  return {
    isConnected: () => Boolean(ws?.readyState === WebSocket.OPEN),
    connect: () => (closedByOwner ? Promise.reject(new Error("Client closed")) : connect()),
    async startStream(params) {
      await connect();
      acc = emptyAccumulator();
      activeCallbacks = params.callbacks;
      sendJson({
        type: "start",
        filename: params.filename,
        include_audio: true,
        session_id: params.sessionId,
        language_mode: params.languageMode,
        voice: params.voiceGender || "female",
      });
    },
    sendChunk(audioBase64: string) {
      if (audioBase64 && ws?.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "chunk", audio_base64: audioBase64 }));
      }
    },
    async finishStream(finalAudioBase64?: string) {
      await connect();
      const promise = awaitTurnCompletion();
      sendJson(
        finalAudioBase64 ? { type: "end", audio_base64: finalAudioBase64 } : { type: "end" }
      );
      return promise;
    },
    async sendFileTurn(params) {
      const audioBase64 = await FileSystem.readAsStringAsync(params.audioUri, {
        encoding: FileSystem.EncodingType.Base64,
      });
      const filename = params.audioUri.split("/").pop() || "recording.m4a";
      await connect();
      acc = emptyAccumulator();
      activeCallbacks = params.callbacks;
      const promise = awaitTurnCompletion();
      sendJson({
        type: "turn",
        filename,
        audio_base64: audioBase64,
        include_audio: true,
        session_id: params.sessionId,
        language_mode: params.languageMode,
        voice: params.voiceGender || "female",
      });
      return promise;
    },
    abortTurn() {
      clearTurnWaiters();
      activeCallbacks = undefined;
    },
    close() {
      closedByOwner = true;
      stopPing();
      clearTurnWaiters();
      ws?.close();
      ws = null;
    },
  };
}
