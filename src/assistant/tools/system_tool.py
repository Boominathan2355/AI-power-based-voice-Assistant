"""Cross-platform system status tool using psutil."""

from __future__ import annotations

import os
from pathlib import Path

import psutil


def _disk_root() -> str:
    anchor = Path.home().anchor
    return anchor if anchor else os.path.abspath(os.sep)


class SystemTool:
    """Report CPU, RAM, disk, and optional battery status."""

    name = "system_status"

    def run(self, args: str = "") -> str:
        """Return a concise spoken summary of system resource usage."""
        cpu = round(psutil.cpu_percent(interval=0.1))
        mem = round(psutil.virtual_memory().percent)
        disk = round(psutil.disk_usage(_disk_root()).percent)

        try:
            battery = psutil.sensors_battery()
        except Exception:
            battery = None
        if battery is not None:
            batt_pct = round(battery.percent)
            return (
                f"CPU {cpu} percent, RAM {mem} percent, "
                f"disk {disk} percent, battery {batt_pct} percent"
            )
        return f"CPU {cpu} percent, RAM {mem} percent, disk {disk} percent"
