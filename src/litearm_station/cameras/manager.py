"""Thread-safe camera manager shared by policy frames and Live View streams.

Features:
* role -> station camera mapping (explicit ``policy.video_roles`` first, then
  ``camera.role`` / camera name match);
* lazy open with reference counting (last release closes the camera);
* latest-JPEG cache with sample timestamps, ``policy.camera_hz`` capture throttle
  and ``policy.video_max_age_s`` freshness checks;
* optional background capture threads per open camera;
* base64 frame lookup for ``video.<role>`` model inputs (no data URL prefix).
"""

from __future__ import annotations

import base64
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Mapping, Sequence

from ..config import video_role_map
from .base import CameraError, create_camera


class CameraManager:
    def __init__(
        self,
        cfg: Any,
        driver: Any = None,
        *,
        camera_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        background: bool = False,
    ) -> None:
        self.cfg = cfg
        self.driver = driver
        self._camera_factory = camera_factory
        self.clock = clock
        self.background = bool(background)
        policy = getattr(cfg, "policy", None)
        self.camera_hz = float(getattr(policy, "camera_hz", 10.0) or 10.0)
        if self.camera_hz <= 0:
            self.camera_hz = 10.0
        self.video_max_age_s = float(getattr(policy, "video_max_age_s", 0.3) or 0.3)
        self._roles: dict[str, str] = video_role_map(cfg)
        self._lock = threading.RLock()
        self._cameras: dict[str, Any] = {}
        self._refs: dict[str, int] = {}
        self._cache: dict[str, tuple[bytes, float]] = {}
        self._last_attempt: dict[str, float] = {}
        self._errors: dict[str, str] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._thread_stops: dict[str, threading.Event] = {}

    # -- role mapping ----------------------------------------------------------

    @property
    def video_roles(self) -> dict[str, str]:
        return dict(self._roles)

    @property
    def role_to_camera(self) -> dict[str, str]:
        return dict(self._roles)

    def resolve_role(self, role: str) -> str | None:
        return self.camera_for_role(role)

    def camera_for_role(self, role: str) -> str | None:
        explicit = (getattr(self.cfg.policy, "video_roles", {}) or {}).get(role)
        if explicit and explicit in self.cfg.cameras:
            return str(explicit)
        for name, cam in self.cfg.cameras.items():
            if (getattr(cam, "role", "") or "") == role:
                return name
        if role in self.cfg.cameras:
            return role
        return self._roles.get(role)

    def camera_sources(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, cam in self.cfg.cameras.items():
            roles = sorted(role for role, target in self._roles.items() if target == name)
            out[name] = {
                "role": getattr(cam, "role", "") or "",
                "type": getattr(cam, "type", "") or "",
                "device": getattr(cam, "device", "") or "",
                "video_roles": roles,
            }
        return out

    # -- camera lifecycle ------------------------------------------------------

    def _build_camera(self, name: str) -> Any:
        cam_cfg = self.cfg.cameras.get(name)
        if cam_cfg is None:
            raise KeyError(name)
        if self._camera_factory is not None:
            try:
                return self._camera_factory(name, cam_cfg, driver=self.driver)
            except TypeError:
                return self._camera_factory(name, cam_cfg)
        if (getattr(cam_cfg, "type", "") or "") == "mujoco":
            return create_camera(name, cam_cfg, driver=self.driver)
        return create_camera(name, cam_cfg)

    def acquire(self, name: str) -> Any:
        """Opens (if needed) and holds a reference to camera ``name``."""
        with self._lock:
            cam = self._cameras.get(name)
            if cam is None:
                cam = self._build_camera(name)
                cam.open()
                self._cameras[name] = cam
                self._cache.pop(name, None)
                self._errors.pop(name, None)
            self._refs[name] = self._refs.get(name, 0) + 1
            if self.background:
                self._start_thread(name)
            return cam

    def release(self, name: str) -> None:
        with self._lock:
            remaining = self._refs.get(name, 1) - 1
            if remaining > 0:
                self._refs[name] = remaining
                return
            self._refs.pop(name, None)
            self._stop_thread(name)
            cam = self._cameras.pop(name, None)
            self._cache.pop(name, None)
            self._last_attempt.pop(name, None)
            if cam is not None:
                try:
                    cam.close()
                except Exception:  # noqa: BLE001
                    pass

    @contextmanager
    def camera_stream(self, name: str):
        cam = self.acquire(name)
        try:
            yield cam
        finally:
            self.release(name)

    def hold_roles(self, roles: Sequence[str]) -> list[str]:
        held: list[str] = []
        for role in roles:
            cam_name = self.camera_for_role(role)
            if cam_name is None or cam_name in held:
                continue
            try:
                self.acquire(cam_name)
                held.append(cam_name)
            except Exception as exc:  # noqa: BLE001 - one bad camera must not break others
                self._errors[cam_name] = str(exc)
        return held

    def release_cameras(self, names: Sequence[str]) -> None:
        for name in names:
            try:
                self.release(name)
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            for name in list(self._threads):
                self._stop_thread(name)
            for name, cam in list(self._cameras.items()):
                try:
                    cam.close()
                except Exception:  # noqa: BLE001
                    pass
            self._cameras.clear()
            self._refs.clear()
            self._cache.clear()
            self._last_attempt.clear()

    # -- background capture ----------------------------------------------------

    def _start_thread(self, name: str) -> None:
        thread = self._threads.get(name)
        if thread is not None and thread.is_alive():
            return
        stop = threading.Event()
        interval = 1.0 / self.camera_hz
        thread = threading.Thread(
            target=self._capture_loop, args=(name, stop, interval), name=f"camera-{name}", daemon=True
        )
        self._thread_stops[name] = stop
        self._threads[name] = thread
        thread.start()

    def _stop_thread(self, name: str) -> None:
        stop = self._thread_stops.pop(name, None)
        thread = self._threads.pop(name, None)
        if stop is not None:
            stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _capture_loop(self, name: str, stop: threading.Event, interval: float) -> None:
        while not stop.is_set():
            self.capture_once(name, now=self.clock())
            stop.wait(interval)

    # -- frame capture / lookup ------------------------------------------------

    def _camera(self, name: str) -> Any | None:
        cam = self._cameras.get(name)
        if cam is not None:
            return cam
        try:
            return self.acquire(name)
        except Exception as exc:  # noqa: BLE001
            self._errors[name] = str(exc)
            return None

    def capture_once(self, name: str, *, now: float | None = None) -> bytes | None:
        """Reads one fresh JPEG from camera ``name`` and updates the cache."""
        now = float(self.clock() if now is None else now)
        with self._lock:
            cam = self._camera(name)
            if cam is None:
                return None
            try:
                jpeg = cam.read_jpeg()
            except Exception as exc:  # noqa: BLE001
                self._errors[name] = str(exc)
                jpeg = None
            self._last_attempt[name] = now
            if jpeg:
                self._cache[name] = (bytes(jpeg), now)
                self._errors.pop(name, None)
                return bytes(jpeg)
            return None

    def latest_frame(self, name: str) -> tuple[bytes, float] | None:
        with self._lock:
            return self._cache.get(name)

    def get_frame(
        self,
        role_or_name: str,
        *,
        now: float | None = None,
        max_age_s: float | None = None,
    ) -> tuple[bytes | None, str]:
        """Returns ``(jpeg_bytes, reason)``; reason is empty on success."""
        now = float(self.clock() if now is None else now)
        max_age = self.video_max_age_s if max_age_s is None else float(max_age_s)
        name = role_or_name if role_or_name in self.cfg.cameras else self.camera_for_role(role_or_name)
        if name is None:
            return None, "no_camera"
        with self._lock:
            running = name in self._threads and self._threads[name].is_alive()
            cached = self._cache.get(name)
            interval = 1.0 / self.camera_hz
            last_attempt = self._last_attempt.get(name)
            should_capture = False
            if not running:
                if cached is None:
                    should_capture = True
                elif last_attempt is None or now - last_attempt >= interval or now < last_attempt:
                    # Throttle to camera_hz; if the cached frame is stale, refresh right away.
                    age_cached = now - cached[1]
                    if age_cached >= interval or age_cached > max_age:
                        should_capture = True
            if should_capture:
                # capture_once acquires the lock (RLock, safe to nest)
                self.capture_once(name, now=now)
                cached = self._cache.get(name)
            if cached is None:
                reason = "error" if name in self._errors else "no_frame"
                return None, reason
            jpeg, ts = cached
            age = now - ts
            if age > max_age:
                return None, "stale"
            if name in self._errors and not jpeg:
                return None, "error"
            return jpeg, ""

    def get_frame_b64(
        self, role_or_name: str, *, now: float | None = None, max_age_s: float | None = None
    ) -> tuple[str | None, str]:
        jpeg, reason = self.get_frame(role_or_name, now=now, max_age_s=max_age_s)
        if jpeg is None:
            return None, reason
        return base64.b64encode(jpeg).decode("ascii"), ""

    def frames_for_roles(
        self, roles: Sequence[str], *, now: float | None = None
    ) -> tuple[dict[str, str], list[str]]:
        """Returns ``({video.<role>: base64_jpeg}, missing_roles)``."""
        now = float(self.clock() if now is None else now)
        frames: dict[str, str] = {}
        missing: list[str] = []
        for role in roles:
            b64, _reason = self.get_frame_b64(role, now=now)
            if b64 is None:
                missing.append(str(role))
            else:
                frames[f"video.{role}"] = b64
        return frames, missing

    def frame_status(self, role: str, *, now: float | None = None) -> dict[str, Any]:
        now = float(self.clock() if now is None else now)
        name = self.camera_for_role(role)
        out: dict[str, Any] = {"role": role, "camera": name, "fresh": False, "age_s": None, "reason": ""}
        if name is None:
            out["reason"] = "no_camera"
            return out
        jpeg, reason = self.get_frame(name, now=now)
        cached = self.latest_frame(name)
        if cached is not None:
            out["age_s"] = round(now - cached[1], 4)
        out["fresh"] = jpeg is not None
        out["reason"] = reason
        if reason == "error" and name in self._errors:
            out["error"] = self._errors[name]
        return out

    def errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)


__all__ = ["CameraManager"]
