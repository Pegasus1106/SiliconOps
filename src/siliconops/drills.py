"""Crash points for recovery drills. Inert unless SILICONOPS_CRASH_AT names the point.

The process exits hard (os._exit, like a kill -9) the first time the named point is reached;
a marker file makes the restarted worker pass through, so each drill crashes exactly once.
"""
from __future__ import annotations

import os
import sys

from siliconops.settings import settings


def crash_point(name: str, key: str = "") -> None:
    target = os.environ.get("SILICONOPS_CRASH_AT")
    if target != name:
        return
    marker = settings().var / "drills" / f"{name}-{key or 'any'}.crashed"
    if marker.exists():
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(os.getpid()))
    print(f"[drill] crashing at {name} ({key})", file=sys.stderr, flush=True)
    os._exit(137)
