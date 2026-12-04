import * as FileSystem from "expo-file-system";
import type { AssistantAction, TurnResponse } from "../types";

export interface WsTurnCallbacks {
  onStage?: (stage: "transcribing" | "thinking") => void;
  onTranscript?: (transcript: string, language: string) => void;
  onReply?: (payload: {
    command: string;
    reply: string;
    action: AssistantAction | null;
    actions: AssistantAction[];
  }) => void;
}

function toWebSocketUrl(serverUrl: string, apiKey: string): string {
  let base = serverUrl.trim();
  while (base.endsWith("/")) {
    base = base.slice(0, -1);
  }
  const wsBase = base.startsWith("https://")
    ? `wss://${base.slice("https://".length)}`
    : base.startsWith("http://")
      ? `ws://${base.slice("http://".length)}`
      : `wss://${base}`;

  const key = apiKey.trim();
  return key
    ? `${wsBase}/api/v1/ws/turn?api_key=${encodeURIComponent(key)}`
    : `${wsBase}/api/v1/ws/turn`;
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
    let transcript = "";
    let language = "en";
    let command = "unmatched";
    let reply = "";
    let action: AssistantAction | null = null;
    let actions: AssistantAction[] = [];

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

    ws.onerror = () => {
      fail(new Error("WebSocket connection failed"));
    };

    ws.onclose = (ev) => {
      if (!settled) {
        fail(new Error(ev.code === 4401 ? "Unauthorized (API key)" : "WebSocket closed"));
      }
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(String(event.data)) as Record<string, unknown>;
        const msgType = String(msg.type || "");
        if (msgType === "status") {
          const stage = msg.stage;
          if (stage === "transcribing" || stage === "thinking") {
            callbacks?.onStage?.(stage);
          }
          return;
        }
        if (msgType === "transcript") {
          transcript = String(msg.transcript || "");
          language = String(msg.language || "en");
          callbacks?.onTranscript?.(transcript, language);
          return;
        }
        if (msgType === "reply") {
          command = String(msg.command || "unmatched");
          reply = String(msg.reply || "");
          action = (msg.action as AssistantAction | null) ?? null;
          actions = Array.isArray(msg.actions) ? (msg.actions as AssistantAction[]) : [];
          callbacks?.onReply?.({ command, reply, action, actions });
          return;
        }
        if (msgType === "audio") {
          settled = true;
          clearTimeout(timeoutId);
          ws.close();
          resolve({
            transcript,
            language,
            command,
            reply,
            action,
            actions,
            audio_base64: typeof msg.audio_base64 === "string" ? msg.audio_base64 : null,
          });
          return;
        }
        if (msgType === "error") {
          fail(new Error(String(msg.detail || "WebSocket turn error")));
        }
      } catch (err) {
        fail(err instanceof Error ? err : new Error("Invalid WebSocket payload"));
      }
    };
  });
}
