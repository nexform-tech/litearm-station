"""Platform link: single-controller lease + heartbeat with disconnect detection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ..platform_client import PlatformApiError, PlatformClient, PlatformUnavailable


@dataclass
class LinkConfig:
    heartbeat_interval_s: float = 2.0
    lease_ttl_s: float = 15.0
    heartbeat_timeout_s: float = 10.0
    reconnect_min_s: float = 1.0
    reconnect_max_s: float = 30.0


class PlatformLink:
    """Drives lease renewals and heartbeats; call ``tick_once`` from the main loop.

    Keeping this synchronous makes the disconnect/watchdog behavior deterministic
    and easy to unit-test with a fake clock and transport.
    """

    def __init__(
        self,
        client: PlatformClient,
        device_id: str,
        session_id: str,
        cfg: LinkConfig,
        *,
        status: str = "ONLINE",
        firmware_version: str = "",
        sdk_version: str = "",
        capabilities: Mapping[str, Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
        on_disconnect: Callable[[str], None] | None = None,
        on_reconnect: Callable[[], None] | None = None,
    ) -> None:
        self.client = client
        self.device_id = device_id
        self.session_id = session_id
        self.cfg = cfg
        self.status = status
        self.firmware_version = firmware_version
        self.sdk_version = sdk_version
        self.capabilities = dict(capabilities or {})
        self.clock = clock
        self.perf_counter = perf_counter
        self.on_disconnect = on_disconnect
        self.on_reconnect = on_reconnect

        self.connected = False
        self.lost_reason = ""
        self.fatal_reason = ""
        self.last_success_at: float | None = None
        self.last_attempt_at: float | None = None
        self.next_reconnect_at: float | None = None
        self.reconnect_backoff = cfg.reconnect_min_s
        self.failures = 0
        self.heartbeats = 0
        self.reconnects = 0
        self.rtt_ms: list[float] = []
        self.last_error = ""
        self._disconnect_notified = False

    # -- lifecycle -----------------------------------------------------------------

    def acquire(self) -> dict[str, Any]:
        """Acquire the lease and send the first heartbeat; raises on conflict."""
        result = self.client.acquire_lease(
            self.device_id, self.session_id, ttl_seconds=int(round(self.cfg.lease_ttl_s))
        )
        self.client.heartbeat(
            self.device_id,
            status=self.status,
            firmware_version=self.firmware_version or None,
            sdk_version=self.sdk_version or None,
            capabilities=self.capabilities or None,
        )
        now = self.clock()
        self.connected = True
        self.lost_reason = ""
        self.fatal_reason = ""
        self.failures = 0
        self.last_success_at = now
        self.last_attempt_at = now
        self.next_reconnect_at = None
        self._disconnect_notified = False
        self.heartbeats += 1
        return result

    def set_status(self, status: str) -> None:
        self.status = status

    def _mark_disconnected(self, reason: str) -> None:
        self.connected = False
        self.lost_reason = reason
        if not self._disconnect_notified and self.on_disconnect is not None:
            self._disconnect_notified = True
            self.on_disconnect(reason)

    def tick_once(self, now: float | None = None) -> dict[str, Any]:
        now = self.clock() if now is None else float(now)
        if self.fatal_reason:
            return {"action": "fatal", "reason": self.fatal_reason}

        if not self.connected:
            return self._maybe_reconnect(now)

        if self.last_attempt_at is not None and now - self.last_attempt_at < self.cfg.heartbeat_interval_s:
            return {"action": "skip"}
        self.last_attempt_at = now

        try:
            t0 = self.perf_counter()
            self.client.acquire_lease(
                self.device_id, self.session_id, ttl_seconds=int(round(self.cfg.lease_ttl_s))
            )
            self.client.heartbeat(
                self.device_id,
                status=self.status,
                firmware_version=self.firmware_version or None,
                sdk_version=self.sdk_version or None,
                capabilities=self.capabilities or None,
            )
            rtt = (self.perf_counter() - t0) * 1000.0
            self.rtt_ms.append(rtt)
            if len(self.rtt_ms) > 2000:
                del self.rtt_ms[:1000]
            self.last_success_at = now
            self.failures = 0
            self.last_error = ""
            self.heartbeats += 1
            return {"action": "heartbeat", "rtt_ms": rtt}
        except PlatformApiError as exc:
            self.last_error = f"{exc.status_code} {exc.code}: {exc.message}"
            if exc.status_code in (401, 403):
                self.fatal_reason = self.last_error
                self._mark_disconnected(self.last_error)
                return {"action": "fatal", "reason": self.last_error}
            if exc.status_code == 409:
                self._mark_disconnected(f"lease lost: {exc.message}")
            else:
                self.failures += 1
                self._check_timeout(now)
            return {"action": "error", "reason": self.last_error}
        except PlatformUnavailable as exc:
            self.last_error = str(exc)
            self.failures += 1
            self._check_timeout(now)
            return {"action": "error", "reason": self.last_error}

    def _check_timeout(self, now: float) -> None:
        if self.last_success_at is None:
            elapsed = float("inf")
        else:
            elapsed = now - self.last_success_at
        if elapsed > self.cfg.heartbeat_timeout_s:
            self._mark_disconnected(f"heartbeat timeout ({elapsed:.1f}s)")

    def _maybe_reconnect(self, now: float) -> dict[str, Any]:
        if self.fatal_reason:
            return {"action": "fatal", "reason": self.fatal_reason}
        if self.next_reconnect_at is not None and now < self.next_reconnect_at:
            return {"action": "wait_reconnect"}
        self.next_reconnect_at = now + self.reconnect_backoff
        self.reconnect_backoff = min(self.cfg.reconnect_max_s, self.reconnect_backoff * 2.0)
        try:
            self.client.acquire_lease(
                self.device_id, self.session_id, ttl_seconds=int(round(self.cfg.lease_ttl_s))
            )
            self.client.heartbeat(
                self.device_id,
                status=self.status,
                firmware_version=self.firmware_version or None,
                sdk_version=self.sdk_version or None,
                capabilities=self.capabilities or None,
            )
        except PlatformApiError as exc:
            self.last_error = f"{exc.status_code} {exc.code}: {exc.message}"
            if exc.status_code in (401, 403):
                self.fatal_reason = self.last_error
            return {"action": "error", "reason": self.last_error}
        except PlatformUnavailable as exc:
            self.last_error = str(exc)
            return {"action": "error", "reason": self.last_error}

        self.connected = True
        self.lost_reason = ""
        self.reconnects += 1
        self.failures = 0
        self.last_success_at = now
        self.last_attempt_at = now
        self.next_reconnect_at = None
        self.reconnect_backoff = self.cfg.reconnect_min_s
        self._disconnect_notified = False
        self.heartbeats += 1
        if self.on_reconnect is not None:
            self.on_reconnect()
        return {"action": "reconnected"}

    def close(self, final_status: str = "OFFLINE") -> dict[str, Any]:
        """Best-effort final heartbeat + lease release."""
        result: dict[str, Any] = {"heartbeat": False, "released": False}
        try:
            self.client.heartbeat(
                self.device_id,
                status=final_status,
                firmware_version=self.firmware_version or None,
                sdk_version=self.sdk_version or None,
            )
            result["heartbeat"] = True
        except (PlatformApiError, PlatformUnavailable) as exc:
            result["heartbeat_error"] = str(exc)
        try:
            self.client.release_lease(self.device_id, self.session_id)
            result["released"] = True
        except (PlatformApiError, PlatformUnavailable) as exc:
            result["release_error"] = str(exc)
        self.connected = False
        return result

    def rtt_summary(self) -> dict[str, float]:
        values = sorted(self.rtt_ms)
        if not values:
            return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        def pct(q: float) -> float:
            pos = (len(values) - 1) * q
            lo = int(pos)
            hi = min(lo + 1, len(values) - 1)
            return values[lo] + (values[hi] - values[lo]) * (pos - lo)
        return {
            "count": len(values),
            "p50_ms": round(pct(0.50), 3),
            "p95_ms": round(pct(0.95), 3),
            "max_ms": round(values[-1], 3),
        }
