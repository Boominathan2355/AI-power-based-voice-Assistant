"""Optional non-blocking WebSocket display server for assistant transcripts."""

from __future__ import annotations

import asyncio

import structlog
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from assistant.config import Settings

logger = structlog.get_logger(__name__)

app = FastAPI(title="Voice Assistant Display")
_connections: set[WebSocket] = set()

_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Voice Assistant Display</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem; background: #111; color: #eee; }
    #log { list-style: none; padding: 0; }
    #log li { padding: 0.5rem 0; border-bottom: 1px solid #333; }
  </style>
</head>
<body>
  <h1>Voice Assistant</h1>
  <ul id="log"></ul>
  <script>
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    const list = document.getElementById("log");
    ws.onmessage = (event) => {
      const li = document.createElement("li");
      li.textContent = event.data;
      list.prepend(li);
    };
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    """Serve a minimal live transcript viewer."""
    return _INDEX_HTML


@app.get("/health")
async def health() -> dict[str, object]:
    """Return local-only health status for service monitoring."""
    return {"status": "ok", "models_loaded": True}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Accept WebSocket clients and keep them connected for broadcasts."""
    await websocket.accept()
    _connections.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        _connections.discard(websocket)


async def broadcast(text: str) -> None:
    """Broadcast a text message to all connected WebSocket clients."""
    if not _connections:
        return
    dead: list[WebSocket] = []
    for ws in list(_connections):
        try:
            await ws.send_text(text)
        except Exception as exc:
            logger.debug("ws_broadcast_drop", error=str(exc))
            dead.append(ws)
    for ws in dead:
        _connections.discard(ws)


def broadcast_sync(text: str) -> None:
    """Best-effort synchronous helper to broadcast text if an event loop is running."""
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(broadcast(text))
    except RuntimeError:
        pass


def run() -> None:
    """Run the optional FastAPI WebSocket display server."""
    settings = Settings()
    uvicorn.run(app, host=settings.ws_host, port=settings.ws_port, log_level="info")
