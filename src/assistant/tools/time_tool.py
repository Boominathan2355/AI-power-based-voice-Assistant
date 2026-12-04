"""Time and date tools."""

from __future__ import annotations

from datetime import datetime


class TimeTool:
    """Report the current local time in 12-hour format."""

    name = "time"

    def run(self, args: str = "") -> str:
        """Return the current time as a short spoken phrase."""
        now_str = datetime.now().strftime("%I:%M %p").lstrip("0")
        return f"It is {now_str}"


class DateTool:
    """Report the current local date."""

    name = "date"

    def run(self, args: str = "") -> str:
        """Return today's date as a short spoken phrase."""
        today_str = datetime.now().strftime("%A, %d %B %Y")
        return f"Today is {today_str}"
