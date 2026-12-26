"""Hardware discovery: serial ports and V4L2 cameras (no hardware opened)."""

from __future__ import annotations

import glob
import os
from pathlib import Path

DEFAULT_SERIAL_PATTERNS = (
    "/dev/ttyACM*",
    "/dev/ttyUSB*",
    "/dev/serial/by-id/*",
)

DEFAULT_CAMERA_PATTERNS = (
    "/dev/v4l/by-id/*",
    "/dev/v4l/by-path/*",
    "/dev/video*",
)


def _expand(patterns: tuple[str, ...] | list[str], base: Path | None = None) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        full = str(base / pattern) if base is not None and not os.path.isabs(pattern) else pattern
        for match in sorted(glob.glob(full)):
            resolved = os.path.realpath(match)
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append(match)
    return found


def discover_serial_ports(
    patterns: tuple[str, ...] | list[str] = DEFAULT_SERIAL_PATTERNS,
    base: Path | None = None,
) -> list[str]:
    return _expand(patterns, base)


def discover_cameras(
    patterns: tuple[str, ...] | list[str] = DEFAULT_CAMERA_PATTERNS,
    base: Path | None = None,
) -> list[str]:
    return _expand(patterns, base)


def default_serial() -> str:
    ports = discover_serial_ports()
    return ports[0] if ports else ""
