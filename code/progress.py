"""Small flushed progress messages for long-running experiment scripts."""

from __future__ import annotations

from datetime import datetime


def progress(message: str) -> None:
    """Print an immediately visible timestamped progress line."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)
