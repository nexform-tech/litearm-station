"""Action-chunk playback and starvation policy (B14).

A model returns a chunk of ``horizon`` action rows at ``action_hz``.  The local
control loop (>= 30 Hz) plays the chunk, linearly interpolating between rows.
When the chunk ends before a new one arrives the station follows the protocol
starvation policy:

    fresh -> hold (keep the last row) -> decelerate (slew rate to zero) -> safe stop

``ChunkPlayer`` is pure and deterministic: callers pass ``now`` so tests can use a
fake clock.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChunkConfig:
    hold_s: float = 0.2
    decelerate_s: float = 0.5
    timeout_s: float = 1.0
    # Request a fresh chunk once the active one has less than this fraction left.
    refresh_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.hold_s < 0 or self.decelerate_s < 0 or self.timeout_s < 0:
            raise ValueError("chunk timing must be non-negative")
        if self.timeout_s < self.hold_s + self.decelerate_s:
            raise ValueError("chunk timeout must be >= hold + decelerate")
        if not 0.0 <= self.refresh_fraction <= 1.0:
            raise ValueError("refresh_fraction must be in [0, 1]")


@dataclass(frozen=True)
class ChunkSample:
    action: np.ndarray
    phase: str  # fresh | hold | decelerate | starved
    speed_scale: float
    remaining_s: float
    expired: bool = False


@dataclass
class ActionChunk:
    rows: np.ndarray
    action_hz: float
    start_time: float
    last_decoded: np.ndarray
    received: int = 0

    @property
    def horizon(self) -> int:
        return int(self.rows.shape[0])

    @property
    def duration_s(self) -> float:
        return self.horizon / self.action_hz

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration_s


class ChunkPlayer:
    """Plays the newest action chunk and enforces the hold->decelerate->stop policy."""

    def __init__(self, config: ChunkConfig | None = None, action_dim: int = 7) -> None:
        self.cfg = config or ChunkConfig()
        self.action_dim = int(action_dim)
        self.chunk: ActionChunk | None = None
        self.chunks_received = 0
        self.chunks_expired = 0
        self.last_phase = ""

    def reset(self) -> None:
        self.chunk = None
        self.last_phase = ""

    def push(
        self,
        rows: np.ndarray,
        *,
        now: float,
        action_hz: float,
        start_offset: int = 0,
    ) -> ActionChunk:
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != self.action_dim:
            raise ValueError(
                f"action chunk must have shape [H, {self.action_dim}], got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("action chunk contains non-finite values")
        if not np.isfinite(action_hz) or action_hz <= 0:
            raise ValueError(f"action_hz must be > 0, got {action_hz}")
        if isinstance(start_offset, bool) or not isinstance(start_offset, int) or start_offset < 0:
            raise ValueError(f"start_offset must be a non-negative integer, got {start_offset!r}")
        offset = min(int(start_offset), arr.shape[0] - 1)
        if offset:
            arr = arr[offset:]
        chunk = ActionChunk(
            rows=arr,
            action_hz=float(action_hz),
            start_time=float(now),
            last_decoded=arr[-1].copy(),
            received=self.chunks_received + 1,
        )
        self.chunk = chunk
        self.chunks_received += 1
        return chunk

    def progress(self, now: float) -> tuple[int, int]:
        """Rows executed since the active chunk was installed and rows still queued."""
        chunk = self.chunk
        if chunk is None:
            return 0, 0
        elapsed = max(0.0, float(now) - chunk.start_time)
        executed = int(elapsed * chunk.action_hz)
        executed = min(max(0, executed), chunk.horizon)
        remaining = max(0, chunk.horizon - 1 - executed)
        return executed, remaining

    def active(self) -> bool:
        return self.chunk is not None

    def remaining_s(self, now: float) -> float:
        if self.chunk is None:
            return 0.0
        return self.chunk.end_time - float(now)

    def needs_refresh(self, now: float) -> bool:
        if self.chunk is None:
            return True
        remaining = self.chunk.end_time - float(now)
        if remaining <= 0:
            return True
        return remaining <= self.chunk.duration_s * self.cfg.refresh_fraction

    def _fresh_action(self, chunk: ActionChunk, now: float) -> np.ndarray:
        elapsed = max(0.0, float(now) - chunk.start_time)
        position = elapsed * chunk.action_hz
        last_index = chunk.horizon - 1
        if position >= last_index:
            return chunk.rows[last_index].copy()
        lo = int(np.floor(position))
        hi = min(lo + 1, last_index)
        frac = position - lo
        if lo == hi or frac <= 0.0:
            return chunk.rows[lo].copy()
        return (chunk.rows[lo] * (1.0 - frac) + chunk.rows[hi] * frac).astype(np.float64)

    def sample(self, now: float) -> ChunkSample:
        chunk = self.chunk
        if chunk is None:
            self.last_phase = "starved"
            return ChunkSample(
                action=np.zeros(self.action_dim, dtype=np.float64),
                phase="starved",
                speed_scale=0.0,
                remaining_s=0.0,
                expired=True,
            )
        remaining = chunk.end_time - float(now)
        if remaining > 0:
            self.last_phase = "fresh"
            action = self._fresh_action(chunk, now)
            chunk.last_decoded = action.copy()
            return ChunkSample(
                action=action,
                phase="fresh",
                speed_scale=1.0,
                remaining_s=max(0.0, remaining),
            )

        late = -remaining
        self.last_phase = "hold"
        if late <= self.cfg.hold_s:
            return ChunkSample(
                action=chunk.last_decoded.copy(),
                phase="hold",
                speed_scale=1.0,
                remaining_s=max(0.0, self.cfg.hold_s - late),
            )
        decel_elapsed = late - self.cfg.hold_s
        if decel_elapsed <= self.cfg.decelerate_s and self.cfg.decelerate_s > 0:
            fraction = 1.0 - (decel_elapsed / self.cfg.decelerate_s)
            self.last_phase = "decelerate"
            return ChunkSample(
                action=chunk.last_decoded.copy(),
                phase="decelerate",
                speed_scale=max(0.0, min(1.0, fraction)),
                remaining_s=max(0.0, self.cfg.decelerate_s - decel_elapsed),
            )
        if late < self.cfg.timeout_s:
            # timeout covers a grace window before the hard stop
            grace = 1.0 - (late - self.cfg.hold_s - self.cfg.decelerate_s) / max(
                1e-9, self.cfg.timeout_s - self.cfg.hold_s - self.cfg.decelerate_s
            )
            self.last_phase = "decelerate"
            return ChunkSample(
                action=chunk.last_decoded.copy(),
                phase="decelerate",
                speed_scale=max(0.0, grace),
                remaining_s=max(0.0, self.cfg.timeout_s - late),
            )
        if self.last_phase != "starved":
            self.chunks_expired += 1
        self.last_phase = "starved"
        return ChunkSample(
            action=chunk.last_decoded.copy(),
            phase="starved",
            speed_scale=0.0,
            remaining_s=0.0,
            expired=True,
        )

    def stats(self) -> dict:
        return {
            "chunks_received": self.chunks_received,
            "chunks_expired": self.chunks_expired,
            "phase": self.last_phase,
            "remaining_s": round(self.remaining_s(0.0), 4) if False else None,
        }


__all__ = ["ActionChunk", "ChunkConfig", "ChunkPlayer", "ChunkSample"]
