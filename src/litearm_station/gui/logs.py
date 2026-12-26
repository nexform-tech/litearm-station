"""JSONL station log: rotating file + in-memory ring buffer for live streaming.

Field names follow the OpenTelemetry-ish shape used by the reference daemon
(``ts``, ``level``, ``category``, ``message``, ``fields``) and secrets are
redacted before they are stored or pushed to clients.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..config import home_dir

LEVELS = ("debug", "info", "warn", "error")
_LEVEL_ORDER = {name: i for i, name in enumerate(LEVELS)}
_SECRET_KEY_HINTS = ("key", "token", "secret", "password", "authorization")


def default_log_dir() -> Path:
    override = os.environ.get("LITEARM_LOG_DIR", "").strip()
    return Path(override).expanduser() if override else home_dir() / "logs"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _redact_value(value: Any, secrets: Iterable[str]) -> Any:
    if isinstance(value, str):
        out = value
        for secret in secrets:
            if secret and secret in out:
                out = out.replace(secret, _mask(secret))
        return out
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(hint in lowered for hint in _SECRET_KEY_HINTS) and isinstance(item, str) and item:
                redacted[str(key)] = _mask(item)
            else:
                redacted[str(key)] = _redact_value(item, secrets)
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, secrets) for item in value]
    return value


def _mask(secret: str) -> str:
    if len(secret) > 12:
        return secret[:6] + "..." + secret[-4:]
    return "***"


class StationLog:
    """Thread-safe log sink shared by the control loop and the HTTP/WS server."""

    def __init__(
        self,
        log_dir: Path | None = None,
        *,
        max_bytes: int = 5 * 1024 * 1024,
        backups: int = 3,
        memory_entries: int = 2000,
        secrets: Iterable[str] = (),
    ) -> None:
        self.log_dir = Path(log_dir) if log_dir is not None else default_log_dir()
        self.path = self.log_dir / "station.jsonl"
        self.max_bytes = int(max_bytes)
        self.backups = int(backups)
        self._entries: deque[dict[str, Any]] = deque(maxlen=int(memory_entries))
        self._seq = 0
        self._lock = threading.Lock()
        self._secrets: list[str] = [s for s in secrets if s]

    def add_secret(self, secret: str) -> None:
        if secret and secret not in self._secrets:
            with self._lock:
                self._secrets.append(secret)

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def log(
        self,
        level: str,
        category: str,
        message: str,
        fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        level = (level or "info").lower()
        if level == "warning":
            level = "warn"
        if level not in _LEVEL_ORDER:
            level = "info"
        ts = time.time()
        with self._lock:
            self._seq += 1
            entry: dict[str, Any] = {
                "t": "log",
                "seq": self._seq,
                "ts": ts,
                "time": _iso(ts),
                "level": level,
                "category": category,
                "message": _redact_value(str(message), self._secrets),
            }
            if fields:
                entry["fields"] = _redact_value(dict(fields), self._secrets)
            self._entries.append(entry)
            self._append_file(entry)
        return entry

    def _append_file(self, entry: Mapping[str, Any]) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size >= self.max_bytes:
                self._rotate()
            line = json.dumps(entry, ensure_ascii=False, allow_nan=False, default=str)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except (OSError, TypeError, ValueError):
            # Logging must never take the control loop down.
            pass

    def _rotate(self) -> None:
        for index in range(self.backups, 0, -1):
            src = self.path if index == 1 else self.path.with_name(f"{self.path.name}.{index - 1}")
            dst = self.path.with_name(f"{self.path.name}.{index}")
            try:
                if src.exists():
                    os.replace(src, dst)
            except OSError:
                pass

    def since(self, seq: int, *, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            entries = [dict(e) for e in self._entries if e["seq"] > int(seq)]
        return entries[: int(limit)]

    def query(
        self,
        *,
        limit: int = 200,
        level: str | None = None,
        category: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the most recent matching entries (file history + memory fallback)."""
        entries = self._read_file()
        if not entries:
            with self._lock:
                entries = [dict(e) for e in self._entries]
        entries = _filter_entries(entries, level=level, category=category, q=q)
        return entries[-int(limit):] if limit and limit > 0 else entries

    def _read_file(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        try:
            if not self.path.exists():
                return entries
            with open(self.path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(item, dict):
                        entries.append(item)
        except OSError:
            pass
        return entries


def _filter_entries(
    entries: list[dict[str, Any]],
    *,
    level: str | None = None,
    category: str | None = None,
    q: str | None = None,
) -> list[dict[str, Any]]:
    out = entries
    if level:
        minimum = _LEVEL_ORDER.get(level.lower())
        if minimum is not None:
            out = [e for e in out if _LEVEL_ORDER.get(str(e.get("level", "info")), 1) >= minimum]
    if category:
        out = [e for e in out if str(e.get("category", "")) == category]
    if q:
        needle = q.lower()
        out = [
            e for e in out
            if needle in str(e.get("message", "")).lower()
            or needle in json.dumps(e.get("fields", {}), ensure_ascii=False).lower()
        ]
    return out


def format_logs(entries: list[dict[str, Any]], fmt: str) -> str:
    """Serialize log entries as JSONL or CSV text for ``/api/export``."""
    fmt = (fmt or "jsonl").lower()
    if fmt == "csv":
        import csv
        import io

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["seq", "time", "level", "category", "message", "fields"])
        for entry in entries:
            writer.writerow([
                entry.get("seq", ""),
                entry.get("time", ""),
                entry.get("level", ""),
                entry.get("category", ""),
                entry.get("message", ""),
                json.dumps(entry.get("fields", {}), ensure_ascii=False),
            ])
        return buffer.getvalue()
    return "".join(json.dumps(e, ensure_ascii=False, default=str) + "\n" for e in entries)
