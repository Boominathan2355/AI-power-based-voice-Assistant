import * as FileSystem from "expo-file-system";
import type { AssistantAction, TurnResponse } from "../types";

export interface WsTurnCallbacks {
  onStage?: (stage: "transcribing" | "thinking") => void;
  onPartialTranscript?: (transcript: string, language: string) => void;
  onTranscript?: (transcript: string, language: string) => void;
  onReply?: (payload: {
    command: string;
    reply: string;
    action: AssistantAction | null;
    actions: AssistantAction[];
  }) => void;
}

export interface WsStreamingSession {
  sendChunk: (audioBase64: string) => void;
  finish: (finalAudioBase64?: string) => Promise<TurnResponse>;
  abort: () => void;
}

interface WsAccumulator {
  transcript: string;
  language: string;
  command: string;
  reply: string;
  action: AssistantAction | null;
  actions: AssistantAction[];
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
  if (msgType === "status") {
    if (msg.stage === "transcribing" || msg.stage === "thinking") {
      callbacks?.onStage?.(msg.stage);
    }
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
  if (msgType === "audio") {
    onComplete({
      transcript: acc.transcript,
      language: acc.language,
      command: acc.command,
      reply: acc.reply,
      action: acc.action,
      actions: acc.actions,
      audio_base64: typeof msg.audio_base64 === "string" ? msg.audio_base64 : null,
    });
    return;
  }
  if (msgType === "error") {
    onError(new Error(readStr(msg.detail, "WebSocket turn error")));
  }
}

export async function sendTurnViaWebSocket(
  params: {
    serverUrl: string;
    apiKey: string;
    audioUri: string;
    sessionId: string;
    languageMode: string;
  },
  callbacks?: WsTurnCallbacks
): Promise<TurnResponse> {
  const audioBase64 = await FileSystem.readAsStringAsync(params.audioUri, {
    encoding: FileSystem.EncodingType.Base64,
  });
  const filename = params.audioUri.split("/").pop() || "recording.m4a";
  const wsUrl = toWebSocketUrl(params.serverUrl, params.apiKey);

  return new Promise<TurnResponse>((resolve, reject) => {
    let settled = false;
    const acc: WsAccumulator = {
      transcript: "",
      language: "en",
      command: "unmatched",
      reply: "",
      action: null,
      actions: [],
    };

    const ws = new WebSocket(wsUrl);
    const timeoutId = setTimeout(() => {
      if (settled) return;
      settled = true;
      ws.close();
      reject(new Error("WebSocket turn timed out"));
    }, 35000);

    const fail = (err: Error) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeoutId);
      ws.close();
      reject(err);
    };

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          type: "turn",
          filename,
          audio_base64: audioBase64,
          include_audio: true,
          session_id: params.sessionId,
          language_mode: params.languageMode,
        })
      );
    };

    ws.onerror = () => fail(new Error("WebSocket connection failed"));
    ws.onclose = (ev) => {
      if (!settled) {
        fail(new Error(ev.code === 4401 ? "Unauthorized (API key)" : "WebSocket closed"));
      }
    };

    ws.onmessage = (event) => {
      processWsEvent(
        event.data,
        acc,
        callbacks,
        (result) => {
          settled = true;
          clearTimeout(timeoutId);
          ws.close();
          resolve(result);
        },
        fail
      );
    };
  });
}

export function openWsStreamingSession(
  params: {
    serverUrl: string;
    apiKey: string;
    filename: string;
    sessionId: string;
    languageMode: string;
  },
  callbacks?: WsTurnCallbacks
): WsStreamingSession {
  const wsUrl = toWebSocketUrl(params.serverUrl, params.apiKey);
  const ws = new WebSocket(wsUrl);

  let opened = false;
  let settled = false;
  const acc: WsAccumulator = {
    transcript: "",
    language: "en",
    command: "unmatched",
    reply: "",
    action: null,
    actions: [],
  };
  const pendingFrames: string[] = [];
  let finishResolve: ((value: TurnResponse) => void) | null = null;
  let finishReject: ((reason: Error) => void) | null = null;
  let timeoutId: ReturnType<typeof setTimeout> | null = null;

  const sendOrQueue = (payload: Record<string, unknown>) => {
    const raw = JSON.stringify(payload);
    if (opened && ws.readyState === WebSocket.OPEN) {
      ws.send(raw);
      return;
    }
    pendingFrames.push(raw);
  };

  const fail = (err: Error) => {
    if (settled) return;
    settled = true;
    if (timeoutId) clearTimeout(timeoutId);
    ws.close();
    finishReject?.(err);
  };

  ws.onopen = () => {
    opened = true;
    ws.send(
      JSON.stringify({
        type: "start",
        filename: params.filename,
        include_audio: true,
        session_id: params.sessionId,
        language_mode: params.languageMode,
      })
    );
    while (pendingFrames.length > 0 && ws.readyState === WebSocket.OPEN) {
      const frame = pendingFrames.shift();
      if (frame) ws.send(frame);
    }
  };

  ws.onerror = () => fail(new Error("WebSocket stream failed"));
  ws.onclose = (ev) => {
    if (!settled && finishReject) {
      fail(new Error(ev.code === 4401 ? "Unauthorized (API key)" : "WebSocket closed"));
    }
  };

  ws.onmessage = (event) => {
    processWsEvent(
      event.data,
      acc,
      callbacks,
      (result) => {
        settled = true;
        if (timeoutId) clearTimeout(timeoutId);
        ws.close();
        finishResolve?.(result);
      },
      fail
    );
  };

  return {
    sendChunk(audioBase64: string) {
      if (!settled && audioBase64) {
        sendOrQueue({ type: "chunk", audio_base64: audioBase64 });
      }
    },
    finish(finalAudioBase64?: string) {
      return new Promise<TurnResponse>((resolve, reject) => {
        if (settled) {
          reject(new Error("WebSocket stream already closed"));
          return;
        }
        finishResolve = resolve;
        finishReject = reject;
        timeoutId = setTimeout(() => fail(new Error("WebSocket stream timed out")), 35000);
        sendOrQueue(
          finalAudioBase64
            ? { type: "end", audio_base64: finalAudioBase64 }
            : { type: "end" }
        );
      });
    },
    abort() {
      settled = true;
      if (timeoutId) clearTimeout(timeoutId);
      ws.close();
    },
  };
}
