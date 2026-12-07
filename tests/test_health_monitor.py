"""Unit tests for the 25-minute server health monitor."""

from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from unittest.mock import patch

from assistant.api.health_monitor import (
    DEFAULT_INTERVAL_MINUTES,
    check_server_health,
    run_monitor,
)


class _FakeResponse:
    def __init__(self, status: int, body: dict[str, object]) -> None:
        self.status = status
        self._buf = BytesIO(json.dumps(body).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_default_interval_is_25_minutes() -> None:
    """Default health check interval is 25 minutes."""
    assert DEFAULT_INTERVAL_MINUTES == 25.0


def test_check_server_health_ok() -> None:
    """check_server_health returns (True, payload) for status=ok."""
    with patch("urllib.request.urlopen", return_value=_FakeResponse(200, {"status": "ok"})):
        healthy, detail = check_server_health("http://127.0.0.1:8000")
    assert healthy is True
    assert detail == {"status": "ok"}


def test_check_server_health_unreachable() -> None:
    """check_server_health returns (False, error) when connection fails."""
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("connection refused"),
    ):
        healthy, detail = check_server_health("http://127.0.0.1:8000")
    assert healthy is False
    assert "connection refused" in str(detail)


def test_run_monitor_once_exit_codes() -> None:
    """run_monitor(..., once=True) exits 0 on healthy and 1 on unhealthy."""
    with patch(
        "assistant.api.health_monitor.check_server_health",
        return_value=(True, {"status": "ok"}),
    ):
        assert run_monitor("http://127.0.0.1:8000", once=True) == 0

    with patch("assistant.api.health_monitor.check_server_health", return_value=(False, "down")):
        assert run_monitor("http://127.0.0.1:8000", once=True) == 1
