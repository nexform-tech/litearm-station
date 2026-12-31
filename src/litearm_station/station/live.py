"""Live View bridge: publishes the station to the platform relay via ``dream.LiveViewClient``.

The bridge is optional and isolated from the control loop:

* the control loop only calls :meth:`LiveViewBridge.update_robot` (a lock-protected
  assignment) each tick;
* a dedicated thread captures camera frames (only for cameras a viewer watches) and calls
  ``LiveViewClient.stream(...)`` at ``live.fps``;
* when a shared ``camera_manager`` is injected the bridge never opens camera devices
  itself: it holds a subscription per live camera and publishes the manager's latest
  shared frame, so Live View, GUI previews and model inputs never compete for the device;
* viewer presses (Start / Stop / Home / Reset / task) are delivered to the station's
  existing ``command()`` entry point, so safety behaviour is identical to local input;
* any error inside the bridge or client is logged and reported in ``stats()`` but never
  propagates into the control loop.
"""

from __future__ import annotations

import base64
import collections
import inspect
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ..config import CameraConfig, Credentials, StationConfig
from ..config import validate_station_config
from ..settings import ensure_dream_importable

# Camera used when live is enabled but no camera is configured (fake driver / demos).
FALLBACK_CAMERA_NAME = "camera"

# Action spaces the Live View protocol accepts (see dream.live._ACTION_SPACES).
LIVE_ACTION_SPACES = ("eef", "joint")
CHECKPOINT_MAX_CHARS = 128


@dataclass(frozen=True)
class LiveModelSelection:
    """Model a viewer chose with Start on a ``live.model_fixed=false`` station.

    Interface with the control loop (B12): the bridge hands this to the command handler as
    ``handler(command, selection=LiveModelSelection(...))`` for a Start that names a model.
    The handler must return ``ok: False`` (or raise) if it cannot run the selection; once the
    switch actually succeeds it may call :meth:`LiveViewBridge.set_running_model`.
    """

    checkpoint: str | None = None
    action_space: str | None = None

    def as_tuple(self) -> tuple[str | None, str | None]:
        return (self.checkpoint, self.action_space)


def _handler_accepts_selection(handler: Callable[..., Any] | None) -> bool:
    """True when the command handler can take the ``selection=`` keyword."""
    if handler is None:
        return False
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "selection" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class LiveBridgeError(Exception):
    """The bridge could not be configured (missing robot id, etc.)."""


def map_station_state(state_value: str | None) -> str:
    """Maps StationController state names to the page's status vocabulary."""
    if state_value == "running":
        return "running"
    if state_value == "error":
        return "error"
    return "idle"


def _read_direct_frame(camera: Any) -> Any:
    """Legacy direct-camera read: RGB ndarray when available, else base64 JPEG."""
    reader = getattr(camera, "read_rgb", None)
    if callable(reader):
        frame = reader()
        if frame is not None:
            return frame
    jpeg = camera.read_jpeg()
    if jpeg is None:
        return None
    return base64.b64encode(jpeg).decode("ascii")


def _manager_errors(manager: Any) -> dict[str, str]:
    getter = getattr(manager, "errors", None)
    if not callable(getter):
        return {}
    try:
        data = getter()
    except Exception:  # noqa: BLE001
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, Mapping) else {}


def _manager_error(manager: Any, name: str) -> str:
    getter = getattr(manager, "camera_error", None)
    if callable(getter):
        try:
            return str(getter(name) or "")
        except Exception:  # noqa: BLE001
            return ""
    return str(_manager_errors(manager).get(name, "") or "")


class _CameraFeeds:
    """Camera frame source used by :class:`LiveViewBridge`.

    Two implementations keep the bridge decoupled from camera ownership:
    direct cameras (legacy / explicit injection) and shared camera-manager
    subscriptions.
    """

    def names(self) -> list[str]:
        return []

    def open(self, log: Callable[[str, str], None] | None = None) -> None:
        return None

    def read(self, name: str, *, max_age_s: float | None = None) -> Any | None:
        return None

    def errors(self) -> dict[str, str]:
        return {}

    def error(self, name: str) -> str:
        return ""

    def close(self) -> None:
        return None


class _DirectCameraFeeds(_CameraFeeds):
    """Owns direct camera instances (legacy path and tests with injected cameras)."""

    def __init__(self, cameras: Mapping[str, Any]) -> None:
        self._cameras = dict(cameras)
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()

    def names(self) -> list[str]:
        return list(self._cameras.keys())

    def _set_error(self, name: str, message: str) -> None:
        with self._lock:
            if message:
                self._errors[name] = message
            else:
                self._errors.pop(name, None)

    def open(self, log: Callable[[str, str], None] | None = None) -> None:
        for name, camera in self._cameras.items():
            try:
                camera.open()
            except Exception as exc:  # noqa: BLE001 - one bad camera must not stop the rest
                self._set_error(name, str(exc))
                if log is not None:
                    log("warn", f"live camera {name} failed to open: {exc}")

    def read(self, name: str, *, max_age_s: float | None = None) -> Any | None:
        camera = self._cameras.get(name)
        return None if camera is None else _read_direct_frame(camera)

    def errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)

    def error(self, name: str) -> str:
        with self._lock:
            return self._errors.get(name, "")

    def close(self) -> None:
        for camera in self._cameras.values():
            try:
                camera.close()
            except Exception:  # noqa: BLE001
                pass


class _ManagedCameraFeeds(_CameraFeeds):
    """Reads Live View frames from a shared camera manager subscription."""

    def __init__(self, manager: Any, names: list[str], *, fps: float | None = None) -> None:
        self._manager = manager
        self._names = list(names)
        self._fps = fps
        self._subs: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()

    def names(self) -> list[str]:
        return list(self._names)

    def _set_error(self, name: str, message: str) -> None:
        with self._lock:
            if message:
                self._errors[name] = message
            else:
                self._errors.pop(name, None)

    def open(self, log: Callable[[str, str], None] | None = None) -> None:
        for name in self._names:
            try:
                sub = self._manager.subscribe(name, fps=self._fps)
            except Exception as exc:  # noqa: BLE001 - keep the others / platform online
                error = str(exc)
                self._set_error(name, error)
                if log is not None:
                    log("warn", f"live camera {name} failed to open: {error}")
                continue
            self._subs[name] = sub
            error = _manager_error(self._manager, name)
            if error:
                self._set_error(name, error)
                if log is not None:
                    log("warn", f"live camera {name} failed to open: {error}")

    def read(self, name: str, *, max_age_s: float | None = None) -> Any | None:
        sub = self._subs.get(name)
        if sub is None:
            self._set_error(name, _manager_error(self._manager, name))
            return None
        payload = sub.latest_live_payload(max_age_s=max_age_s)
        if payload is None:
            self._set_error(name, _manager_error(self._manager, name))
            return None
        self._set_error(name, "")
        return payload

    def errors(self) -> dict[str, str]:
        with self._lock:
            merged = dict(self._errors)
        for name, error in _manager_errors(self._manager).items():
            if name in self._names:
                merged[name] = error
        return merged

    def error(self, name: str) -> str:
        local = ""
        with self._lock:
            local = self._errors.get(name, "")
        return _manager_error(self._manager, name) or local

    def close(self) -> None:
        with self._lock:
            subs = list(self._subs.values())
            self._subs.clear()
        for sub in subs:
            try:
                sub.close()
            except Exception:  # noqa: BLE001
                pass


class LiveViewBridge:
    """Thread-safe facade around ``dream.LiveViewClient`` for one station."""

    def __init__(
        self,
        cfg: StationConfig,
        creds: Credentials,
        *,
        driver: Any = None,
        device_id: str = "",
        command_handler: Callable[[str], Any] | None = None,
        client_factory: Callable[..., Any] | None = None,
        camera_factory: Callable[[str, CameraConfig], Any] | None = None,
        cameras: Mapping[str, Any] | None = None,
        camera_manager: Any = None,
        log: Callable[[str, str], None] | None = None,
        lease_guard: Callable[[], bool] | None = None,
        prompt_handler: Callable[[str], Any] | None = None,
    ) -> None:
        validate_station_config(cfg)
        self.cfg = cfg
        self.creds = creds
        self.driver = driver
        self.command_handler = command_handler
        self._client_factory = client_factory
        self._camera_factory = camera_factory
        self._log_cb = log
        self._lease_guard = lease_guard
        self._prompt_handler = prompt_handler
        self.robot_id = (cfg.live.robot_id or device_id or cfg.robot.id).strip()
        self.relay_url = (cfg.live.relay_url or creds.resolved_gateway_url(cfg)).rstrip("/")
        self.model = (cfg.live.model or cfg.policy.checkpoint).strip()
        # Model the station is actually running, as reported to the page.
        self._active_model: tuple[str | None, str | None] = (self.model or None, None)
        self._accepts_selection = _handler_accepts_selection(command_handler)
        self._manager: Any = None
        selected = self._selected_cameras()
        if cameras is None and camera_factory is None and camera_manager is not None and selected:
            # Shared mode: the manager owns the camera sources; the bridge only subscribes.
            self._manager = camera_manager
            self._cameras: dict[str, Any] = {}
            self._camera_names = selected
            self._feeds: _CameraFeeds = _ManagedCameraFeeds(
                camera_manager, selected, fps=self.cfg.live.fps
            )
        else:
            self._cameras = self._build_cameras(cameras)
            self._camera_names = list(self._cameras.keys())
            self._feeds = _DirectCameraFeeds(self._cameras)
        self._arm_name, _ = cfg.primary_arm()

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._client: Any = None
        self._dream_client: Any = None
        self._task = cfg.live.prompt.strip()
        self._status = "idle"
        self._error: str | None = None
        self._joints: list[float] | None = None
        self._last_frames: dict[str, Any] = {}
        self._camera_errors: dict[str, str] = {}
        self._last_error = ""
        self._error_count = 0
        self._frame_times: collections.deque[float] = collections.deque(maxlen=240)
        self._frames_captured = 0
        self._loops = 0

    # -- construction helpers ------------------------------------------------------

    def _selected_cameras(self) -> list[str]:
        return list(self.cfg.live.cameras) or list(self.cfg.cameras.keys())

    def _build_cameras(self, override: Mapping[str, Any] | None) -> dict[str, Any]:
        if override is not None:
            return dict(override)
        selected = self._selected_cameras()
        if not selected:
            fallback_cfg = CameraConfig(device="", role=FALLBACK_CAMERA_NAME, type="fake")
            selected = [FALLBACK_CAMERA_NAME]
            sources_cfg = {FALLBACK_CAMERA_NAME: fallback_cfg}
        else:
            sources_cfg = dict(self.cfg.cameras)
        cameras: dict[str, Any] = {}
        for name in selected:
            cam_cfg = sources_cfg[name]
            if self._camera_factory is not None:
                cameras[name] = self._camera_factory(name, cam_cfg)
            else:
                from ..cameras import create_camera

                cameras[name] = create_camera(name, cam_cfg, driver=self.driver)
        return cameras

    def _log(self, level: str, message: str) -> None:
        if self._log_cb is not None:
            try:
                self._log_cb(level, message)
            except Exception:  # noqa: BLE001
                pass

    # -- lifecycle -----------------------------------------------------------------

    @property
    def started(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> "LiveViewBridge":
        if not self.robot_id:
            raise LiveBridgeError("live.robot_id is empty and robot.id is not registered")
        if not self.creds.api_key:
            raise LiveBridgeError("Live View needs a platform API key")
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="station-live", daemon=True)
        self._thread.start()
        return self

    def close(self, timeout_s: float = 4.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        self._thread = None
        self._client = None

    # -- control loop side ---------------------------------------------------------

    def update_robot(
        self,
        *,
        status: str,
        joints: list[float] | None = None,
        error: str | None = None,
    ) -> None:
        """Updates what the bridge publishes; called from the control loop each tick."""
        with self._lock:
            self._status = map_station_state(status)
            self._error = error
            self._joints = None if joints is None else [float(v) for v in joints]

    def set_task(self, task: str) -> None:
        with self._lock:
            self._task = str(task or "").strip()

    def set_dream_client(self, dream_client: Any) -> None:
        """Attaches the policy's DreamClient so the page also receives model round-trip timing."""
        self._dream_client = dream_client
        client = self._client
        if client is not None:
            try:
                client.dream_client = dream_client
            except Exception:  # noqa: BLE001
                pass

    def set_running_model(
        self,
        checkpoint: str | None = None,
        action_space: str | None = None,
    ) -> None:
        """Reports the model the control loop is actually running (B12 calls this after a switch).

        ``checkpoint`` empty/None falls back to the configured model; ``action_space`` must be
        ``"eef"``, ``"joint"`` or None.
        """
        if action_space is not None and action_space not in LIVE_ACTION_SPACES:
            raise ValueError(
                f"action_space must be one of {LIVE_ACTION_SPACES} or None, got {action_space!r}"
            )
        cp = (checkpoint or "").strip() or self.model or None
        with self._lock:
            self._active_model = (cp, action_space)

    def _set_active_model(self, checkpoint: str | None, action_space: str | None) -> None:
        cp = (checkpoint or "").strip() or self.model or None
        with self._lock:
            self._active_model = (cp, action_space)

    def model_state(self) -> tuple[str | None, str | None]:
        with self._lock:
            return self._active_model

    # -- publish thread ------------------------------------------------------------

    def _make_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(
                self.robot_id,
                api_key=self.creds.api_key,
                face_blur=self.cfg.live.face_blur,
                model_fixed=self.cfg.live.model_fixed,
                cameras=self._camera_names,
                dream_client=self._dream_client,
            )
        ensure_dream_importable()
        import dream  # noqa: E402

        # LiveViewClient reads the relay base from DREAM_API_URL at construction.
        previous = os.environ.get("DREAM_API_URL")
        os.environ["DREAM_API_URL"] = self.relay_url
        try:
            return dream.LiveViewClient(
                self.robot_id,
                api_key=self.creds.api_key,
                dream_client=self._dream_client,
                face_blur=self.cfg.live.face_blur,
                model_fixed=self.cfg.live.model_fixed,
                cameras=self._camera_names,
            )
        finally:
            if previous is None:
                os.environ.pop("DREAM_API_URL", None)
            else:
                os.environ["DREAM_API_URL"] = previous

    def _run(self) -> None:
        client = None
        try:
            client = self._make_client()
            self._client = client
            client.register_callback(self._on_event, home=True, reset=True, prompt=True)
            self._feeds.open(log=self._log)
            period = 1.0 / max(1, int(self.cfg.live.fps))
            next_t = time.monotonic()
            while not self._stop.is_set():
                try:
                    self._publish_once(client)
                except Exception as exc:  # noqa: BLE001 - never let publishing crash the thread
                    self._error_count += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    if self._error_count == 1 or self._error_count % 100 == 0:
                        self._log("warn", f"live publish error: {self._last_error}")
                self._loops += 1
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
                else:
                    next_t = time.monotonic()
        except Exception as exc:  # noqa: BLE001 - startup failures stay local to Live View
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._log("warn", f"live bridge stopped: {self._last_error}")
        finally:
            self._feeds.close()
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
            self._client = None

    def _read_frame(self, camera: Any) -> Any:
        return _read_direct_frame(camera)

    def _live_frame_max_age_s(self) -> float:
        """How old a shared frame may be before Live stops publishing it."""
        fps = max(1, int(self.cfg.live.fps or 1))
        return max(2.0 / float(fps), 0.1)

    def _publish_once(self, client: Any) -> None:
        stats = client.stats()
        watched = set(stats.get("streams") or [])
        max_age_s = self._live_frame_max_age_s()
        obs: dict[str, Any] = {}
        for name in self._camera_names:
            if name not in watched:
                continue
            try:
                frame = self._feeds.read(name, max_age_s=max_age_s)
            except Exception as exc:  # noqa: BLE001
                self._camera_errors[name] = str(exc)
                frame = None
            if frame is not None:
                self._last_frames[name] = frame
                self._frames_captured += 1
                self._frame_times.append(time.monotonic())
                self._camera_errors.pop(name, None)
            else:
                error = self._feeds.error(name)
                if error:
                    self._camera_errors[name] = error
            previous = self._last_frames.get(name)
            if previous is not None:
                obs[f"video.{name}"] = previous
        with self._lock:
            status = self._status
            error = self._error
            joints = self._joints
            task = self._task
            active_model = self._active_model
        arms = {self._arm_name: (joints, 0.0)} if joints is not None else None
        client.stream(
            obs,
            status,
            arms=arms,
            error=error,
            prompt=task or None,
            model=active_model,
        )

    # -- viewer events -------------------------------------------------------------

    def _read_model_selection(
        self, client: Any
    ) -> tuple[LiveModelSelection | None, str | None]:
        """Reads the viewer's model choice from ``client.get_model()`` for a Start.

        Returns ``(selection, error)``: ``(None, None)`` for an empty selection (keep the
        currently running model), an error string when the selection is malformed or
        unsupported by the protocol, otherwise the validated selection.
        """
        try:
            raw = client.get_model()
        except Exception as exc:  # noqa: BLE001 - report to the page, never crash the link thread
            return None, f"get_model failed: {type(exc).__name__}: {exc}"
        if raw is None:
            return None, None
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            return None, "invalid model selection: expected (checkpoint, action_space)"
        checkpoint_raw, action_space_raw = raw
        action_space: str | None = None
        if action_space_raw is not None:
            if not isinstance(action_space_raw, str):
                return None, "invalid action_space: expected 'eef', 'joint' or None"
            action_space = action_space_raw.strip()
            if action_space not in LIVE_ACTION_SPACES:
                return None, (
                    f"invalid action_space {action_space_raw!r}: expected one of "
                    f"{LIVE_ACTION_SPACES}"
                )
        checkpoint: str | None = None
        if checkpoint_raw is not None:
            if not isinstance(checkpoint_raw, str):
                return None, "invalid checkpoint: expected a string"
            checkpoint = checkpoint_raw.strip()
            if not checkpoint:
                return None, "invalid checkpoint: empty"
            if len(checkpoint) > CHECKPOINT_MAX_CHARS:
                return None, (
                    f"invalid checkpoint: longer than {CHECKPOINT_MAX_CHARS} characters"
                )
        if checkpoint is None:
            if action_space is not None:
                return None, "invalid model selection: action_space requires a checkpoint"
            return None, None
        return LiveModelSelection(checkpoint=checkpoint, action_space=action_space), None

    def _matches_current_model(self, selection: LiveModelSelection) -> bool:
        """Whether the fixed station policy can truthfully run this selection as-is.

        The joint policy consumes joint targets, so ``joint`` (or an unspecified space)
        on the configured checkpoint is already what the station runs.
        """
        return selection.checkpoint == (self.model or None) and selection.action_space in (
            None,
            "joint",
        )

    def _control_allowed(self) -> bool:
        guard = self._lease_guard
        if guard is None:
            return True
        try:
            return bool(guard())
        except Exception:  # noqa: BLE001 - fail closed on guard errors
            return False

    def _on_event(self, event: Any) -> dict[str, Any] | None:
        value = getattr(event, "value", str(event))
        if value in ("start", "end", "home", "reset", "prompt") and not self._control_allowed():
            message = "lease not held"
            self._log("warn", f"live {value} rejected: {message}")
            return {
                "ok": False,
                "message": message,
                "error": message,
                "state": self._display_state(),
            }
        client = self._client
        if value == "start":
            if client is not None:
                prompt = client.get_prompt()
                if prompt:
                    self.set_task(prompt)
            selection: LiveModelSelection | None = None
            if client is not None and not self.cfg.live.model_fixed:
                selection, error = self._read_model_selection(client)
                if error is not None:
                    self._log("warn", f"live start rejected: {error}")
                    return {"state": self._display_state(), "error": error}
            if selection is None:
                return self._dispatch_command("start")
            if not self._accepts_selection:
                if not self._matches_current_model(selection):
                    error = (
                        "model selection is not supported by this station controller: "
                        f"requested checkpoint {selection.checkpoint!r} "
                        f"action_space {selection.action_space!r}"
                    )
                    self._log("warn", f"live start rejected: {error}")
                    return {"state": self._display_state(), "error": error}
                result = self._dispatch_command("start")
            else:
                result = self._dispatch_command("start", selection=selection)
            if self._command_ok(result):
                self._set_active_model(selection.checkpoint, selection.action_space)
            return result
        if value == "end":
            return self._dispatch_command("stop")
        if value == "home":
            return self._dispatch_command("home")
        if value == "reset":
            return self._dispatch_command("reset")
        if value == "prompt":
            prompt = None
            if client is not None:
                prompt = client.get_prompt()
                if prompt:
                    self.set_task(prompt)
            if self._status == "running":
                if self._prompt_handler is not None and prompt:
                    try:
                        handled = self._prompt_handler(prompt)
                    except Exception as exc:  # noqa: BLE001 - report to page, keep running
                        self._log("warn", f"live prompt update failed: {type(exc).__name__}: {exc}")
                        handled = False
                    if handled:
                        return {"state": self._status}
                return self._dispatch_command("stop")
            return {"state": self._status}
        return None

    @staticmethod
    def _command_ok(result: Any) -> bool:
        if isinstance(result, Mapping):
            if result.get("ok") is False:
                return False
            if result.get("error"):
                return False
        return True

    def _display_state(self, state_value: str | None = None) -> str:
        with self._lock:
            current = self._status
        mapped = map_station_state(state_value) if state_value is not None else current
        return mapped if mapped in ("idle", "running", "error") else current

    def _dispatch_command(
        self, command: str, *, selection: LiveModelSelection | None = None
    ) -> dict[str, Any] | None:
        if self.command_handler is None:
            return {"state": self._display_state(), "error": "station command handler is not attached"}
        try:
            if selection is not None and self._accepts_selection:
                result = self.command_handler(command, selection=selection)
            else:
                result = self.command_handler(command)
        except Exception as exc:  # noqa: BLE001 - report to the page, keep running
            return {"state": self._display_state(), "error": f"{type(exc).__name__}: {exc}"}
        if isinstance(result, Mapping):
            ok = bool(result.get("ok", True))
            state = self._display_state(str(result.get("state")) if result.get("state") else None)
            if ok:
                return {"state": state}
            return {"state": state, "error": str(result.get("message") or f"{command} refused")}
        return {"state": self._display_state()}

    # -- introspection -------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        client = self._client
        client_stats: dict[str, Any] | None
        try:
            client_stats = client.stats() if client is not None else None
        except Exception:  # noqa: BLE001
            client_stats = None
        now = time.monotonic()
        while self._frame_times and now - self._frame_times[0] > 1.0:
            self._frame_times.popleft()
        with self._lock:
            task = self._task
            status = self._status
            active_model = self._active_model
        connected = bool(client_stats.get("linked")) if isinstance(client_stats, dict) else False
        camera_errors = self._feeds.errors()
        camera_errors.update(self._camera_errors)
        return {
            "enabled": True,
            "started": self.started,
            "connected": connected,
            "robot_id": self.robot_id,
            "relay_url": self.relay_url,
            "model": active_model[0],
            "action_space": active_model[1],
            "model_fixed": bool(self.cfg.live.model_fixed),
            "supports_model_selection": not bool(self.cfg.live.model_fixed),
            "task": task,
            "status": status,
            "streams": list(client_stats.get("streams") or []) if client_stats else [],
            "reconnects": int(client_stats.get("reconnects", 0)) if client_stats else 0,
            "errors": int(client_stats.get("errors", 0)) if client_stats else 0,
            "dropped_frames": client_stats.get("dropped_frames", {}) if client_stats else {},
            "frames_captured": self._frames_captured,
            "capture_fps": len(self._frame_times),
            "loops": self._loops,
            "last_error": self._last_error,
            "camera_errors": camera_errors,
            "client": client_stats,
        }
