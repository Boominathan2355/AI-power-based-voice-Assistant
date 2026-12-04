"""Periodic server health monitor checking /health every 25 minutes by default."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import structlog

from assistant.config import Settings
from assistant.logging_setup import configure_logging

logger = structlog.get_logger(__name__)

DEFAULT_INTERVAL_MINUTES = 25.0


def check_server_health(
    base_url: str,
    *,
    timeout_s: float = 8.0,
) -> tuple[bool, dict[str, Any] | str]:
    """Query GET /health and return (is_healthy, payload_or_error)."""
    health_url = f"{base_url.rstrip('/')}/health"
    req = urllib.request.Request(health_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, str(exc)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return False, "Invalid JSON response"

    if not isinstance(data, dict) or data.get("status") != "ok":
        return False, f"Unexpected health payload: {data}"
    return True, data


def run_monitor(
    base_url: str,
    *,
    interval_minutes: float = DEFAULT_INTERVAL_MINUTES,
    once: bool = False,
    timeout_s: float = 8.0,
) -> int:
    """Check server health once or continuously every interval_minutes."""
    interval_s = max(1.0, interval_minutes * 60.0)
    while True:
        healthy, detail = check_server_health(base_url, timeout_s=timeout_s)
        if healthy:
            logger.info("server_health_ok", url=base_url, detail=detail)
        else:
            logger.error("server_health_failed", url=base_url, error=detail)

        if once:
            return 0 if healthy else 1

        try:
            time.sleep(interval_s)
        except KeyboardInterrupt:
            logger.info("health_monitor_stopped")
            return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the 25-minute server health checker."""
    settings = Settings()
    configure_logging(settings.log_level)

    default_host = "127.0.0.1" if settings.api_host == "0.0.0.0" else settings.api_host
    default_url = f"http://{default_host}:{settings.api_port}"

    parser = argparse.ArgumentParser(description="Periodic server health monitor")
    parser.add_argument("--url", default=default_url, help="Base URL of the assistant API")
    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=DEFAULT_INTERVAL_MINUTES,
        help="Check interval in minutes (default: 25)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single health check and exit 0/1 (useful for cron)",
    )
    args = parser.parse_args(argv)

    return run_monitor(
        args.url,
        interval_minutes=args.interval_minutes,
        once=args.once,
    )


if __name__ == "__main__":
    sys.exit(main())
