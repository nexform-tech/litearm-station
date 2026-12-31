"""Thread-safe camera manager: the station's single shared frame source.

Every physical camera is created, opened and read exactly once here; Live View,
GUI MJPEG previews and model ``video.<role>`` inputs all read the shared latest
:class:`FrameSnapshot` instead of touching the device themselves.

Features:
* role -> station camera mapping (explicit ``policy.video_roles`` first, then
  ``camera.role`` / camera name match);
* lazy open with reference counting (last release closes the camera);
* latest-frame snapshot (JPEG and, for cameras exposing ``read_rgb``, RGB) with
  sample timestamps, ``policy.camera_hz`` / subscriber demand capture rate and
  ``policy.video_max_age_s`` freshness checks;
* per-camera background capture thread (hardware reads never run in consumer
  threads unless no background thread is running);
* :meth:`CameraManager.subscribe` subscriptions with dynamic ``fps`` demand;
* base64 frame lookup for ``video.<role>`` model inputs (no data URL prefix).
"""

from __future__ import annotations

import base64
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

from ..config import video_role_map
from .registry import create_camera

# Capture rate bounds: subscribers may raise the rate above ``policy.camera_hz``
# but never above ``MAX_CAPTURE_HZ``.
MIN_CAPTURE_HZ = 1.0
MAX_CAPTURE_HZ = 30.0
DEFAULT_JPEG_QUALITY = 80


@dataclass(frozen=True)
class FrameSnapshot:
    """Immutable latest frame of one camera, shared by every consumer."""

    camera: str
    seq: int
    captured_at: float
    wall_time: float
    rgb: Any | None = None
    jpeg: bytes | None = None


def _encode_jpeg_rgb(rgb: Any, quality: int = DEFAULT_JPEG_QUALITY) -> bytes | None:
    """Encodes an RGB array to JPEG when OpenCV is available (optional dependency)."""
    try:
        import cv2  # type: ignore
        import numpy as np

        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return None
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None
    except Exception:  # noqa: BLE001 - encoding is best-effort; JPEG-free sources still work for Live
        return None


class CameraSubscription:
    """One consumer's claim on a managed camera (e.g. a Live View stream).

    Closing the subscription releases its reference; the camera is closed when
    the last consumer (subscription, preview or model lookup) leaves.
    """

    def __init__(self, manager: "CameraManager", name: str, *, fps: float | None = None) -> None:
        self._manager = manager
        self.name = name
        self._fps = fps
        self._closed = False
        self._b64_seq = -1
        self._b64 = ""

    @property
    def fps(self) -> float | None:
        with self._manager._lock:
            return self._fps

    def set_fps(self, fps: float | None) -> None:
        """Changes this consumer's capture-rate demand (``None``/0 = no demand)."""
        with self._manager._lock:
            self._fps = None if fps is None else float(fps)

    def latest(self, *, max_age_s: float | None = None) -> FrameSnapshot | None:
        """Non-blocking read of the latest shared snapshot (``None`` when stale/absent)."""
        with self._manager._lock:
            if self._closed:
                return None
        return self._manager.latest_snapshot(self.name, max_age_s=max_age_s)

    def latest_jpeg(self, *, max_age_s: float | None = None) -> bytes | None:
        snap = self.latest(max_age_s=max_age_s)
        return None if snap is None else snap.jpeg

    def latest_live_payload(self, *, max_age_s: float | None = None) -> Any | None:
        """Live View payload: RGB ndarray when available, else base64 JPEG string."""
        snap = self.latest(max_age_s=max_age_s)
        if snap is None:
            return None
        if snap.rgb is not None:
            return snap.rgb
        if snap.jpeg is None:
            return None
        if self._b64_seq != snap.seq:
            self._b64 = base64.b64encode(snap.jpeg).decode("ascii")
            self._b64_seq = snap.seq
        return self._b64

    def close(self) -> None:
        self._manager._unsubscribe(self)

    def __enter__(self) -> "CameraSubscription":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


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
        self.jpeg_quality = int(getattr(policy, "jpeg_quality", DEFAULT_JPEG_QUALITY) or DEFAULT_JPEG_QUALITY)
        self._roles: dict[str, str] = video_role_map(cfg)
        self._lock = threading.RLock()
        self._cameras: dict[str, Any] = {}
        self._refs: dict[str, int] = {}
        self._cache: dict[str, tuple[bytes, float]] = {}
        self._snapshots: dict[str, FrameSnapshot] = {}
        self._seq: dict[str, int] = {}
        self._last_attempt: dict[str, float] = {}
        self._errors: dict[str, str] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._thread_stops: dict[str, threading.Event] = {}
        self._subscriptions: dict[str, dict[int, CameraSubscription]] = {}
        self._read_locks: dict[str, threading.Lock] = {}
        self._conditions: dict[str, threading.Condition] = {}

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
        return create_camera(name, cam_cfg, driver=self.driver)

    def acquire(self, name: str) -> Any:
        """Opens (if needed) and holds a reference to camera ``name``."""
        with self._lock:
            cam = self._cameras.get(name)
            if cam is None:
                cam = self._build_camera(name)
                cam.open()
                self._cameras[name] = cam
                self._cache.pop(name, None)
                self._snapshots.pop(name, None)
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
            stop, thread = self._detach_thread_locked(name)
        # Stop the capture thread before closing the camera; it may need the lock
        # to publish its last frame, so never join while holding it.
        if stop is not None:
            stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        cam = None
        with self._lock:
            if self._refs.get(name, 0) > 0:
                return  # re-acquired while the old capture thread was stopping
            cam = self._cameras.pop(name, None)
            self._cache.pop(name, None)
            self._snapshots.pop(name, None)
            self._last_attempt.pop(name, None)
            self._notify_locked(name)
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
        pending: list[threading.Thread] = []
        with self._lock:
            for name in list(self._threads):
                stop, thread = self._detach_thread_locked(name)
                if stop is not None:
                    stop.set()
                if thread is not None and thread is not threading.current_thread():
                    pending.append(thread)
            for subs in self._subscriptions.values():
                for sub in subs.values():
                    sub._closed = True
            self._subscriptions.clear()
        for thread in pending:
            thread.join(timeout=1.0)
        with self._lock:
            cameras = list(self._cameras.values())
            self._cameras.clear()
            self._refs.clear()
            self._cache.clear()
            self._snapshots.clear()
            self._last_attempt.clear()
            for name in list(self._conditions):
                self._notify_locked(name)
        for cam in cameras:
            try:
                cam.close()
            except Exception:  # noqa: BLE001
                pass

    # -- subscriptions ---------------------------------------------------------

    def subscribe(self, name: str, *, fps: float | None = None) -> CameraSubscription:
        """Holds a consumer subscription on camera ``name``.

        Opening failures are recorded in ``errors()`` instead of raised so a
        single bad camera never blocks Live View; the background capture loop
        (when enabled) keeps retrying so the camera recovers once available.
        """
        if name not in self.cfg.cameras:
            raise KeyError(name)
        sub = CameraSubscription(self, name, fps=fps)
        with self._lock:
            self._subscriptions.setdefault(name, {})[id(sub)] = sub
            try:
                self.acquire(name)
            except Exception as exc:  # noqa: BLE001 - recorded, retried by the capture loop
                self._errors[name] = str(exc)
                if self.background:
                    self._start_thread(name)
        return sub

    @contextmanager
    def subscription(self, name: str, *, fps: float | None = None) -> Iterator[CameraSubscription]:
        sub = self.subscribe(name, fps=fps)
        try:
            yield sub
        finally:
            sub.close()

    def _unsubscribe(self, sub: CameraSubscription) -> None:
        with self._lock:
            if sub._closed:
                return
            sub._closed = True
            subs = self._subscriptions.get(sub.name)
            if subs is not None:
                subs.pop(id(sub), None)
                if not subs:
                    self._subscriptions.pop(sub.name, None)
        self.release(sub.name)

    def _target_hz_locked(self, name: str) -> float:
        demand = self.camera_hz
        for sub in self._subscriptions.get(name, {}).values():
            fps = sub._fps
            if fps is not None and fps > 0:
                demand = max(demand, float(fps))
        return min(max(demand, MIN_CAPTURE_HZ), MAX_CAPTURE_HZ)

    def _rgb_wanted_locked(self, name: str, cam: Any) -> bool:
        if not callable(getattr(cam, "read_rgb", None)):
            return False
        return bool(self._subscriptions.get(name))

    # -- background capture ----------------------------------------------------

    def _start_thread(self, name: str) -> None:
        thread = self._threads.get(name)
        if thread is not None and thread.is_alive():
            return
        stop = threading.Event()
        thread = threading.Thread(
            target=self._capture_loop, args=(name, stop), name=f"camera-{name}", daemon=True
        )
        self._thread_stops[name] = stop
        self._threads[name] = thread
        thread.start()

    def _detach_thread_locked(
        self, name: str
    ) -> tuple[threading.Event | None, threading.Thread | None]:
        stop = self._thread_stops.pop(name, None)
        thread = self._threads.pop(name, None)
        return stop, thread

    def _stop_thread(self, name: str) -> None:
        with self._lock:
            stop, thread = self._detach_thread_locked(name)
        if stop is not None:
            stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _capture_loop(self, name: str, stop: threading.Event) -> None:
        while not stop.is_set():
            self.capture_once(name, now=self.clock())
            with self._lock:
                interval = 1.0 / self._target_hz_locked(name)
            stop.wait(interval)

    def _condition_locked(self, name: str) -> threading.Condition:
        cond = self._conditions.get(name)
        if cond is None:
            cond = threading.Condition(self._lock)
            self._conditions[name] = cond
        return cond

    def _notify_locked(self, name: str) -> None:
        cond = self._conditions.get(name)
        if cond is not None:
            cond.notify_all()

    # -- frame capture / lookup ------------------------------------------------

    def _camera(self, name: str) -> Any | None:
        """Returns the open camera, opening it on demand (caller holds ``_lock``)."""
        cam = self._cameras.get(name)
        if cam is not None:
            return cam
        try:
            return self.acquire(name)
        except Exception as exc:  # noqa: BLE001
            self._errors[name] = str(exc)
            return None

    def _read_camera(self, cam: Any, rgb_wanted: bool) -> tuple[Any, Any, str]:
        """Reads one frame from ``cam`` (the only place hardware is touched)."""
        jpeg = None
        rgb = None
        error = ""
        read_jpeg = getattr(cam, "read_jpeg", None)
        read_rgb = getattr(cam, "read_rgb", None)
        has_jpeg = callable(read_jpeg)
        has_rgb = callable(read_rgb)
        if has_jpeg:
            try:
                jpeg = read_jpeg()
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
                jpeg = None
        if has_rgb and (rgb_wanted or not has_jpeg):
            try:
                rgb = read_rgb()
            except Exception as exc:  # noqa: BLE001
                if not error:
                    error = str(exc)
                rgb = None
        return jpeg, rgb, error

    def capture_once(self, name: str, *, now: float | None = None) -> bytes | None:
        """Reads one fresh frame from camera ``name`` and publishes it.

        Serialized per camera by a read lock so the device is never read by two
        threads at once. Returns the JPEG bytes when available.
        """
        now = float(self.clock() if now is None else now)
        with self._lock:
            cam = self._camera(name)
            if cam is None:
                self._notify_locked(name)
                return None
            read_lock = self._read_locks.setdefault(name, threading.Lock())
            rgb_wanted = self._rgb_wanted_locked(name, cam)
        with read_lock:
            with self._lock:
                if self._cameras.get(name) is not cam:
                    return None  # released while waiting for the read lock
                rgb_wanted = self._rgb_wanted_locked(name, cam)
            jpeg, rgb, error = self._read_camera(cam, rgb_wanted)
        jpeg_bytes = bytes(jpeg) if jpeg else None
        if jpeg_bytes is None and rgb is not None:
            jpeg_bytes = _encode_jpeg_rgb(rgb, self.jpeg_quality)
        success = jpeg_bytes is not None or rgb is not None
        with self._lock:
            self._last_attempt[name] = now
            if success:
                seq = self._seq.get(name, 0) + 1
                self._seq[name] = seq
                self._snapshots[name] = FrameSnapshot(
                    camera=name,
                    seq=seq,
                    captured_at=now,
                    wall_time=time.time(),
                    rgb=rgb,
                    jpeg=jpeg_bytes,
                )
                if jpeg_bytes is not None:
                    self._cache[name] = (jpeg_bytes, now)
                self._errors.pop(name, None)
            elif error:
                self._errors[name] = error
            self._notify_locked(name)
        return jpeg_bytes

    def capture_now(self, name: str, *, timeout_s: float = 1.0) -> FrameSnapshot | None:
        """Returns a fresh snapshot, waiting for the capture thread if it is running."""
        if name not in self.cfg.cameras:
            raise KeyError(name)
        timeout_s = max(0.0, float(timeout_s))
        with self._lock:
            before = self._seq.get(name, 0)
            thread = self._threads.get(name)
            running = thread is not None and thread.is_alive()
            cond = self._condition_locked(name) if running else None
        if not running or cond is None:
            self.capture_once(name, now=self.clock())
            return self.latest_snapshot(name)
        with cond:
            cond.wait_for(
                lambda: self._seq.get(name, 0) > before or not self._is_thread_alive(name),
                timeout=timeout_s,
            )
        return self.latest_snapshot(name)

    def _is_thread_alive(self, name: str) -> bool:
        thread = self._threads.get(name)
        return thread is not None and thread.is_alive()

    def latest_snapshot(
        self, name: str, *, max_age_s: float | None = None, now: float | None = None
    ) -> FrameSnapshot | None:
        with self._lock:
            snap = self._snapshots.get(name)
            if snap is None:
                return None
            if max_age_s is not None:
                ref = float(self.clock() if now is None else now)
                if ref - snap.captured_at > float(max_age_s):
                    return None
            return snap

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
            interval = 1.0 / self._target_hz_locked(name)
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
            self.capture_once(name, now=now)
        with self._lock:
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

    def camera_error(self, name: str) -> str:
        with self._lock:
            return self._errors.get(name, "")

    def errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)


__all__ = ["CameraManager", "CameraSubscription", "FrameSnapshot", "MAX_CAPTURE_HZ"]
