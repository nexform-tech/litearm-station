"""StationService: shared control loop, state snapshot, and command entry point.

Both the CLI (``litearm robot up``) and the GUI daemon own exactly one
``StationService``.  It reuses the existing driver, ``StationController``,
``PlatformLink`` and policy code unchanged so the GUI never bypasses the CLI's
safety constraints.
"""

from __future__ import annotations

import copy
import inspect
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from ..cameras import CameraManager, available_camera_types
from ..config import (
    ConfigError,
    Credentials,
    StationConfig,
    apply_credentials_to_env,
    calibration_digest,
    capabilities,
    config_from_dict,
    config_to_dict,
    delete_calibration,
    load_calibration,
    postprocess_in_station_enabled,
    resolve_driver_plugin,
    resolve_postprocess,
    save_calibration,
    save_credentials,
    save_station_config,
    validate_postprocess_config,
    validate_station_config,
)
from ..contract import ContractResolver, PreflightResult, compatible_embodiment, ready_vector
from ..discovery import discover_cameras, discover_serial_ports
from ..drivers import create_driver
from ..platform_client import PlatformApiError, PlatformClient, PlatformUnavailable
from ..policy_client import (
    PolicyStats,
    fetch_contract_extras,
    fetch_trained_inputs,
    trained_input_warnings,
)
from ..station.controller import ControlConfig, StationController, StationState
from ..station.kinematics import PoseIKError
from ..station.state import StateResolver
from ..station.errors import RunnerError
from ..station.link import LinkConfig, PlatformLink
from ..station.tasks import legacy_embodiment_config, make_task
from ..station.policy import (
    ACTION_SPACES,
    PolicyCompatibilityError,
    PolicyRegistry,
    PolicySelection,
    default_policy_registry,
    open_policy_from_registry,
    selection_from_any,
)
from .logs import StationLog, default_log_dir, format_logs

MOTION_ACTIONS = ("start", "stop", "home", "reset")
CONTROL_ACTIONS = MOTION_ACTIONS + ("estop",)
CHECKPOINT_MAX_CHARS = 128


# -- shared helpers (also re-exported by station.runner) --------------------------


def control_config(
    cfg: StationConfig,
    arm_cfg: Any = None,
    joint_count: int = 7,
    *,
    actuators: list[str] | tuple[str, ...] | None = None,
    limits: list[list[float]] | None = None,
    checkpoint: str | None = None,
    model_defaults: Mapping[str, Any] | None = None,
) -> ControlConfig:
    """Generic control-loop timing/safety config with layered postprocess."""
    resolved = resolve_postprocess(
        cfg,
        actuators=actuators,
        limits=limits,
        checkpoint=checkpoint,
        model_defaults=model_defaults,
    )
    if resolved["errors"]:
        raise ConfigError("; ".join(resolved["errors"]))
    post = resolved["effective"] if postprocess_in_station_enabled() else {}
    post = post if isinstance(post, Mapping) else {}
    window = post.get("window") if isinstance(post.get("window"), Mapping) else {}
    ready = window.get("ready") if window else None
    span = window.get("span") if window else None
    ema_alpha = float(post.get("ema_alpha", getattr(cfg.station, "control_ema_alpha", 1.0)))
    offset = post.get("level_offset") or ()
    _ = arm_cfg, joint_count
    return ControlConfig(
        control_hz=cfg.station.control_hz,
        max_speed=cfg.station.max_speed,
        ema_alpha=ema_alpha,
        watchdog_timeout_s=cfg.station.watchdog_timeout_s,
        safe_stop=cfg.station.safe_stop,
        policy_action_hz=cfg.policy.action_hz,
        chunk_hold_s=cfg.policy.chunk_hold_s,
        chunk_decelerate_s=cfg.policy.chunk_decelerate_s,
        chunk_timeout_s=cfg.policy.chunk_timeout_s,
        postprocess_ready=tuple(float(v) for v in ready) if ready is not None else None,
        postprocess_span=tuple(float(v) for v in span) if span is not None else None,
        postprocess_max_speed=(
            float(post["max_speed"]) if post.get("max_speed") is not None else None
        ),
        postprocess_level_offset=tuple(float(v) for v in offset),
    )


def create_policy(
    cfg: StationConfig,
    creds: Credentials,
    ready: np.ndarray,
    selection: Any = None,
    *,
    registry: PolicyRegistry | None = None,
    actuation_spec: Any = None,
    action_width: int | None = None,
    camera_manager: Any = None,
    driver: Any = None,
):
    """Open the configured policy backend for ``selection`` (default: configured checkpoint)."""
    backend = cfg.policy.backend
    selected = selection_from_any(selection)
    if selected is None:
        selected = PolicySelection(checkpoint=cfg.policy.checkpoint, action_space=None)
    else:
        selected = selected.normalized(cfg.policy.checkpoint)
    if selected.action_space is None and getattr(cfg.policy, "action_space", "joint") != "joint":
        selected = PolicySelection(
            checkpoint=selected.checkpoint, action_space=cfg.policy.action_space
        )
    if selected.action_space is not None and selected.action_space not in ACTION_SPACES:
        raise PolicyCompatibilityError(
            f"invalid action_space {selected.action_space!r}: expected one of {ACTION_SPACES}"
        )
    if backend == "platform":
        active_registry = registry or default_policy_registry()
        if selected.effective_action_space == "eef" and driver is not None:
            if active_registry._eef_mapper_for(cfg.robot.embodiment) is None:
                get_solver = getattr(driver, "pose_ik_solver", None)
                solver = None
                if callable(get_solver):
                    try:
                        solver = get_solver()
                    except Exception:  # noqa: BLE001
                        solver = None
                if solver is not None:
                    from ..station.eef import EefToJointMap

                    spec = actuation_spec
                    if spec is None and hasattr(driver, "actuation_spec"):
                        spec = driver.actuation_spec()
                    mapper = EefToJointMap(
                        solver,
                        tuple(spec or ()),
                        eef_cfg=getattr(cfg.policy, "eef", None),
                        ready=ready,
                    )
                    active_registry = PolicyRegistry(
                        list(getattr(active_registry, "_adapters", [])),
                        dict(getattr(active_registry, "_eef_mappers", {})),
                    )
                    active_registry.register_eef_mapper(cfg.robot.embodiment, mapper)
        return open_policy_from_registry(
            active_registry,
            selected,
            cfg=cfg,
            creds=creds,
            ready=ready,
            settings=policy_settings(cfg, creds),
            actuation_spec=actuation_spec,
            action_width=action_width,
            camera_manager=camera_manager,
            video_max_age_s=(cfg.policy.video_max_age_s if camera_manager is not None else None),
        )
    raise RunnerError(f"unsupported policy backend: {backend!r}")


def policy_settings(cfg: StationConfig, creds: Credentials):
    from ..config import build_policy_settings

    return build_policy_settings(cfg, creds)


class ZeroPolicy:
    """Deterministic hold pose policy used by the fake driver without a backend."""

    def __init__(self, action_dim: int = 7, target: Any = None) -> None:
        self.action_dim = int(action_dim)
        self.target = (
            np.zeros(self.action_dim, dtype=np.float32)
            if target is None
            else np.asarray(target, dtype=np.float32).reshape(self.action_dim).copy()
        )
        self.stats = PolicyStats()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.stats.requests += 1
        return self.target.copy()

    def close(self) -> None:
        return None


def default_gui_policy_factory(
    cfg: StationConfig,
    creds: Credentials,
    ready: np.ndarray,
    selection: Any = None,
    *,
    registry: PolicyRegistry | None = None,
    actuation_spec: Any = None,
    action_width: int | None = None,
    camera_manager: Any = None,
):
    """Fake driver + no inference credentials -> zero policy so the UI is usable offline."""
    if resolve_driver_plugin(cfg.driver) == "fake" and cfg.policy.backend == "platform" and not creds.api_key:
        selected = selection_from_any(selection)
        fallback = (cfg.live.model or cfg.policy.checkpoint or "").strip()
        if selected is None or (
            (selected.checkpoint or fallback) == fallback
            and selected.effective_action_space == "joint"
        ):
            return ZeroPolicy(action_dim=len(ready), target=ready)
    return create_policy(
        cfg,
        creds,
        ready,
        selection,
        registry=registry,
        actuation_spec=actuation_spec,
        action_width=action_width,
        camera_manager=camera_manager,
    )


def preflight_policy_support(
    driver: Any,
    policy: Any,
    *,
    cfg: StationConfig | None = None,
    state_resolver: Any = None,
    cameras: Any = None,
    actuation_spec: Any = None,
    ready: Any = None,
    action_space: str = "joint",
) -> PreflightResult:
    """Runs the contract resolver preflight for a policy and a driver."""
    resolver = ContractResolver(
        cfg, driver, state_resolver, cameras, actuation_spec=actuation_spec, ready=ready
    )
    config = getattr(policy, "embodiment_config", None)
    if not isinstance(config, Mapping):
        config = getattr(getattr(cfg, "policy", None), "embodiment_config", None)
    if not isinstance(config, Mapping):
        n = len(actuation_spec) if actuation_spec is not None else len(getattr(policy, "ready", []) or [])
        config = legacy_embodiment_config(
            getattr(getattr(cfg, "policy", None), "observation_schema", None),
            getattr(getattr(cfg, "policy", None), "action_schema", None),
            int(n or 7),
        )
    result = resolver.preflight(
        policy, embodiment_config=config, action_space=action_space, action_hz=getattr(cfg.policy, "action_hz", None) if cfg else None
    )
    extra_required = getattr(policy, "required_state_parts", None)
    if callable(extra_required):
        extra_required = extra_required()
    if extra_required:
        missing = resolver.state_resolver.missing_parts(list(extra_required))
        if missing:
            result.missing_parts = sorted(set(result.missing_parts) | set(missing))
            result.errors.append(
                f"driver cannot provide state part(s) {missing} required by the model"
            )
            result.ok = False
    return result


def ensure_observation_support(driver: Any, policy: Any) -> None:
    """Deprecated compatibility wrapper; prefer :class:`ContractResolver` preflight."""
    required = getattr(policy, "required_state_parts", None)
    if callable(required):
        required = required()
    if not required:
        return
    supported = {"arm_q", "joint_pos", "arm_dq", "joint_vel"}
    try:
        spec = driver.actuation_spec() if hasattr(driver, "actuation_spec") else ()
        supported |= {str(getattr(a, "name", "")) for a in spec}
        supported |= {f"joint{i + 1}" for i in range(sum(1 for a in spec if getattr(a, "kind", "joint") == "joint"))}
    except Exception:  # noqa: BLE001
        pass
    missing = sorted(set(required) - supported)
    if missing:
        name = getattr(driver, "name", type(driver).__name__)
        raise PolicyCompatibilityError(
            f"driver {name!r} cannot provide state part(s) {missing} required by the model's "
            "embodiment_config; refusing to start"
        )


def collect_observations(driver: Any, task: Any) -> dict[str, Any]:
    """Deprecated; state parts are resolved by :class:`StateResolver`."""
    return {}


def policy_summary(policy: Any) -> dict[str, Any] | None:
    stats = getattr(policy, "stats", None)
    if stats is None or not hasattr(stats, "summary"):
        return None
    return stats.summary()


def close_policy(policy: Any) -> None:
    if policy is not None and hasattr(policy, "close"):
        try:
            policy.close()
        except Exception:  # noqa: BLE001
            pass


def make_client(cfg: StationConfig, creds: Credentials, client: PlatformClient | None) -> PlatformClient:
    if client is not None:
        return client
    if not creds.api_key:
        raise RunnerError("API key is missing; run `litearm auth login` first")
    return PlatformClient(creds.resolved_api_url(cfg), creds.api_key)


def require_device_id(cfg: StationConfig) -> str:
    if not cfg.robot.id:
        raise RunnerError("robot.id is missing; run `litearm setup` to register the device first")
    return cfg.robot.id


def mask_secret(value: str) -> str:
    if not value:
        return ""
    return value[:6] + "..." + value[-4:] if len(value) > 12 else "***"


def _deep_merge(base: Any, patch: Any) -> Any:
    if isinstance(base, Mapping) and isinstance(patch, Mapping):
        out = {k: copy.deepcopy(v) for k, v in base.items()}
        for key, value in patch.items():
            out[key] = _deep_merge(out[key], value) if key in out else copy.deepcopy(value)
        return out
    return copy.deepcopy(patch)


def _camera_specs(value: Any) -> list[str] | None:
    if not value:
        return None
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part) for part in value]


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class StationService:
    """Thread-safe owner of driver/controller/link/policy and the control loop."""

    def __init__(
        self,
        cfg: StationConfig,
        creds: Credentials,
        *,
        cfg_path: Path | None = None,
        creds_path: Path | None = None,
        client: PlatformClient | None = None,
        driver: Any = None,
        policy_factory: Callable[[], Any] | None = None,
        dry_run: bool = False,
        local: bool = False,
        log_category: str = "station",
        on_log: Callable[[str, str, str], None] | None = None,
        log: StationLog | None = None,
        log_dir: Path | None = None,
        log_interval_s: float = 5.0,
        session_prefix: str = "up",
        live_enabled: bool | None = None,
        live_bridge_factory: Callable[..., Any] | None = None,
        policy_registry: PolicyRegistry | None = None,
    ) -> None:
        self.cfg = cfg
        self.creds = creds
        self.cfg_path = Path(cfg_path) if cfg_path is not None else None
        self.creds_path = Path(creds_path) if creds_path is not None else None
        self.client = client
        self._driver_override = driver
        self._policy_factory_override = policy_factory
        self.dry_run = bool(dry_run)
        self.local = bool(local)
        self.log_category = log_category
        self._on_log = on_log
        self.log_interval_s = float(log_interval_s)
        self.session_prefix = session_prefix
        self.live_enabled = live_enabled
        self._live_bridge_factory = live_bridge_factory
        self._policy_registry = policy_registry
        self.live: Any = None
        self._live_error = ""
        self.log = log or StationLog(
            log_dir if log_dir is not None else default_log_dir(),
            secrets=[creds.api_key] if creds.api_key else (),
        )
        self.save_dialog: Callable[[str], str | None] | None = None

        # lifecycle objects (guarded by _cmd_lock for mutation)
        self._cmd_lock = threading.RLock()
        self._camera_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._started = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock: Any = None
        self._session_id = ""
        self._drv: Any = None
        self._controller: StationController | None = None
        self._link: PlatformLink | None = None
        self._policy: Any = None
        self._policy_selection: PolicySelection | None = None
        self._ctrl_cfg: ControlConfig | None = None
        self._open_driver = False
        self._exit_code = 0
        self._start_error = ""
        self._platform_error = ""
        self._q = np.zeros(7, dtype=np.float64)
        self._dq = np.zeros(7, dtype=np.float64)
        self._target = np.zeros(7, dtype=np.float64)
        self._cameras: dict[str, Any] = {}
        self._camera_refs: dict[str, int] = {}
        self._state: Any = None
        self._camera_manager: CameraManager | None = None
        self._actuation: tuple[Any, ...] = ()
        self._contract_warnings: list[str] = []
        self._arm_error = ""
        self._platform_disconnect_reason = ""
        self._last_caps_arm_state = ""
        self._probe_drv: Any = None
        self._state_providers: list[Any] = []
        self._models_cache: tuple[float, dict[str, Any]] | None = None
        self._policy_postprocess: dict[str, Any] | None = None

    def _arm_status(self, driver: Any = None) -> dict[str, Any]:
        drv = self._drv if driver is None else driver
        controller = self._controller
        if drv is None:
            return {
                "connected": False,
                "state": "error" if self._arm_error else "offline",
                "enabled": False,
                "error": self._arm_error,
                "driver": resolve_driver_plugin(self.cfg.driver),
            }
        if controller is not None:
            state = controller.state.value
            error = (
                controller.reason
                if controller.state == StationState.ERROR and controller.reason
                else self._arm_error
            )
        else:
            state = "error" if self._arm_error else "idle"
            error = self._arm_error
        return {
            "connected": True,
            "state": state,
            "enabled": bool(self._open_driver),
            "error": error or "",
            "driver": getattr(drv, "name", resolve_driver_plugin(self.cfg.driver)),
        }

    def _camera_status(self) -> dict[str, Any]:
        errors: dict[str, str] = {}
        live = self.live
        if live is not None:
            try:
                errors.update(dict(live.stats().get("camera_errors") or {}))
            except Exception:  # noqa: BLE001
                pass
        manager = self._camera_manager
        if manager is not None:
            try:
                errors.update(manager.errors())
            except Exception:  # noqa: BLE001
                pass
        status: dict[str, Any] = {}
        for name, cam in self.cfg.cameras.items():
            snap = None
            if manager is not None:
                latest = getattr(manager, "latest_snapshot", None)
                if callable(latest):
                    try:
                        snap = latest(name)
                    except Exception:  # noqa: BLE001
                        snap = None
            status[name] = {
                "type": getattr(cam, "type", "") or "auto",
                "role": getattr(cam, "role", "") or "",
                "device": getattr(cam, "device", "") or "",
                "error": errors.get(name, ""),
                "last_frame_at": snap.wall_time if snap is not None else None,
                "seq": int(snap.seq) if snap is not None else 0,
            }
        return status

    def _update_link_capabilities(self) -> None:
        link = self._link
        if link is None:
            return
        try:
            link.capabilities = self._runtime_capabilities()
        except Exception:  # noqa: BLE001
            pass

    def _sync_live_arm_state(self) -> None:
        live = self.live
        if live is None:
            return
        if self._controller is not None:
            return
        try:
            live.update_robot(
                status="idle",
                joints=None,
                error=self._arm_error or "机械臂未连接/未使能 (arm offline)",
            )
        except Exception:  # noqa: BLE001 - Live View never affects station lifecycle
            pass

    def _runtime_capabilities(self, driver: Any = None) -> dict[str, Any]:
        caps = capabilities(self.cfg)
        drv = driver if driver is not None else self._drv
        if drv is not None:
            try:
                driver_caps = drv.capabilities()
                if driver_caps.get("actuators"):
                    caps["actuators"] = driver_caps["actuators"]
            except Exception:  # noqa: BLE001
                pass
            if self._actuation and not caps.get("actuators"):
                caps["actuators"] = [
                    a.to_dict() if hasattr(a, "to_dict") else dict(a) for a in self._actuation
                ]
        state = self._state
        if state is not None:
            try:
                caps["observation_parts"] = state.available_parts()
                if hasattr(state, "capabilities"):
                    caps["state_capabilities"] = state.capabilities()
            except Exception:  # noqa: BLE001
                pass
        manager = self._camera_manager
        if manager is not None:
            try:
                caps["video_roles"] = manager.video_roles
                caps["camera_sources"] = manager.camera_sources()
            except Exception:  # noqa: BLE001
                pass
        arm = self._arm_status(drv)
        caps["arm"] = arm
        caps["arm_connected"] = bool(arm.get("connected"))
        caps["arm_state"] = str(arm.get("state") or "")
        caps["camera_status"] = self._camera_status()
        return caps

    # -- logging -------------------------------------------------------------------

    def _log(self, level: str, message: str, category: str | None = None, **fields: Any) -> None:
        cat = category or self.log_category
        entry = self.log.log(level, cat, message, fields or None)
        if self._on_log is not None:
            try:
                self._on_log(entry["level"], cat, entry["message"])
            except Exception:  # noqa: BLE001
                pass

    def logs_since(self, seq: int, *, limit: int = 500) -> list[dict[str, Any]]:
        return self.log.since(seq, limit=limit)

    def log_seq(self) -> int:
        return self.log.seq

    # -- lifecycle -----------------------------------------------------------------

    @property
    def started(self) -> bool:
        return self._started

    @property
    def controller(self) -> StationController | None:
        return self._controller

    @property
    def link(self) -> PlatformLink | None:
        return self._link

    @property
    def driver(self) -> Any:
        return self._drv

    @property
    def policy(self) -> Any:
        return self._policy

    def note_error(self, message: str) -> None:
        self._start_error = str(message)

    def _open_driver_and_controller(self) -> StationController:
        """Open the arm driver on demand and build the controller for a start request.

        Platform link/heartbeat and camera/Live View run independently; a failed arm
        open only blocks motion and leaves the station online.
        """
        if self._controller is not None:
            return self._controller
        drv = self._driver_override or create_driver(self.cfg, read_only=self.dry_run)
        try:
            drv.open()
        except Exception as exc:
            try:
                drv.close()
            except Exception:  # noqa: BLE001
                pass
            self._arm_error = f"机械臂未连接/未使能 (arm not ready): {exc}"
            self._update_link_capabilities()
            self._sync_live_arm_state()
            raise RunnerError(self._arm_error) from exc
        try:
            arm_cfg = getattr(drv, "_arm_cfg", None)
            _, arm = self.cfg.primary_arm()
            actuation = tuple(drv.actuation_spec())
            if not actuation:
                raise RunnerError("driver reported no actuators (actuation_spec() is empty)")
            ready = ready_vector(
                drv, actuation, arm.home, gripper_home=getattr(arm, "gripper_home", None)
            )
            joint_count = sum(1 for a in actuation if getattr(a, "kind", "joint") == "joint")
            state_resolver = StateResolver(
                drv, actuation=actuation, providers=self._state_providers
            )
            for warning in state_resolver.load_warnings:
                self._log("warn", warning)
            actuator_names = [str(getattr(a, "name", f"actuator{i}")) for i, a in enumerate(actuation)]
            limits = [[float(a.lower), float(a.upper)] for a in actuation]
            ctrl_cfg = control_config(
                self.cfg,
                arm_cfg,
                joint_count,
                actuators=actuator_names,
                limits=limits,
                checkpoint=self.cfg.policy.checkpoint,
            )
            self._policy_postprocess = resolve_postprocess(
                self.cfg,
                actuators=actuator_names,
                limits=limits,
                checkpoint=self.cfg.policy.checkpoint,
            )
            self._log(
                "info",
                f"postprocess effective={self._policy_postprocess['effective']} "
                f"sources={self._policy_postprocess['sources']}",
            )
            for warning in self._policy_postprocess["warnings"]:
                self._log("warn", f"postprocess: {warning}")
            embodiment = (self.cfg.robot.embodiment or "").strip()
            if not embodiment and hasattr(drv, "describe"):
                try:
                    embodiment = drv.describe().id
                except Exception:  # noqa: BLE001
                    embodiment = ""
            task = make_task(
                embodiment,
                joint_count=joint_count,
                observation_schema=self.cfg.policy.observation_schema,
                action_schema=self.cfg.policy.action_schema,
                embodiment_config=self.cfg.policy.embodiment_config,
                action_width=len(actuation),
            )
            controller = StationController(
                drv,
                ready,
                ctrl_cfg,
                dry_run=self.dry_run,
                task=task,
                state_resolver=state_resolver,
                actuation_spec=actuation,
                action_schema=self.cfg.policy.action_schema,
            )
        except BaseException:
            try:
                drv.close()
            except Exception:  # noqa: BLE001
                pass
            raise
        if self._camera_manager is not None:
            self._camera_manager.driver = drv
        with self._state_lock:
            self._q = np.zeros(len(actuation), dtype=np.float64)
            self._dq = np.zeros(len(actuation), dtype=np.float64)
            self._target = np.asarray(ready, dtype=np.float64).copy()
        self._drv = drv
        self._open_driver = True
        self._actuation = actuation
        self._state = state_resolver
        self._ctrl_cfg = ctrl_cfg
        self._controller = controller
        self._arm_error = ""
        live = self.live
        if live is not None:
            try:
                live.driver = drv
            except Exception:  # noqa: BLE001
                pass
            self._sync_live_arm_state()
        self._update_link_capabilities()
        self._log(
            "info",
            f"arm connected: driver={getattr(drv, 'name', resolve_driver_plugin(self.cfg.driver))} "
            f"actuators={len(actuation)}",
        )
        return controller

    def _on_platform_disconnect(self, reason: str) -> None:
        message = f"platform disconnect: {reason}"
        self._platform_disconnect_reason = str(reason)
        controller = self._controller
        if controller is not None:
            controller.emergency_stop(message)
        else:
            self._log("warn", f"{message} (arm not connected)")

    def start(self, *, autostart: bool = False) -> "StationService":
        from ..station.runner import LocalLock  # lazy: runner imports this module

        if self._started:
            return self
        apply_credentials_to_env(self.creds, self.cfg)
        device_id = self.cfg.robot.id
        if not device_id:
            if self.local or resolve_driver_plugin(self.cfg.driver) == "fake":
                device_id = "local"
            else:
                raise RunnerError("robot.id is missing; run `litearm setup` to register the device first")
        if not self.local and not self.dry_run and resolve_driver_plugin(self.cfg.driver) != "fake":
            if not (self.creds.api_key and self.cfg.robot.id):
                raise RunnerError(
                    "platform credentials/device registration required for the "
                    f"{resolve_driver_plugin(self.cfg.driver)!r} driver (login + setup, or pass --local)"
                )
        session_id = f"{self.session_prefix}-{uuid.uuid4().hex}"
        lock = LocalLock(device_id)
        lock.acquire(session_id, device_id)
        unknown_cameras = sorted(
            {cam.type for cam in self.cfg.cameras.values() if cam.type and cam.type not in available_camera_types()}
        )
        if unknown_cameras:
            lock.release()
            raise RunnerError(
                f"unknown camera type(s) {unknown_cameras}; available: {', '.join(available_camera_types())}. "
                "Install the driver plugin that provides the camera type."
            )

        camera_manager = CameraManager(self.cfg, driver=None, background=True)
        try:
            from ..perception import load_state_providers

            state_providers = load_state_providers(self.cfg)
        except Exception as exc:  # noqa: BLE001
            lock.release()
            camera_manager.close()
            raise RunnerError(f"perception provider load failed: {exc}") from exc
        # Fake driver and dry-run stay eager (no hardware side effects); real hardware
        # drivers are opened lazily on the first start command.
        eager = self.dry_run or resolve_driver_plugin(self.cfg.driver) == "fake"
        link: PlatformLink | None = None
        platform_error = ""
        open_driver = False
        drv: Any = None
        try:
            with self._cmd_lock:
                self._lock = lock
                self._session_id = session_id
                self._camera_manager = camera_manager
                self._link = None
                self._policy = None
                self._policy_selection = None
                self._platform_error = ""
                self._exit_code = 0
                self._start_error = ""
                self._arm_error = ""
                self._platform_disconnect_reason = ""
                self._last_caps_arm_state = ""
                self._contract_warnings = []
                self._state_providers = state_providers
                self._policy_postprocess = None
                self._drv = None
                self._controller = None
                self._ctrl_cfg = None
                self._state = None
                self._actuation = ()
                self._open_driver = False
                _, arm_cfg_default = self.cfg.primary_arm()
                home = np.asarray(arm_cfg_default.home, dtype=np.float64)
                self._q = np.zeros(len(home), dtype=np.float64)
                self._dq = np.zeros(len(home), dtype=np.float64)
                self._target = home.copy()

            if eager:
                self._open_driver_and_controller()
                drv = self._drv
                open_driver = self._open_driver

            if not self.local and not self.dry_run and self.creds.api_key and self.cfg.robot.id:
                api = make_client(self.cfg, self.creds, self.client)
                link = PlatformLink(
                    api,
                    self.cfg.robot.id,
                    session_id,
                    LinkConfig(
                        heartbeat_interval_s=self.cfg.station.heartbeat_interval_s,
                        lease_ttl_s=self.cfg.station.lease_ttl_s,
                        heartbeat_timeout_s=self.cfg.station.heartbeat_timeout_s,
                    ),
                    status="ONLINE",
                    firmware_version=self.cfg.robot.firmware_version,
                    sdk_version=self.cfg.robot.sdk_version,
                    capabilities=self._runtime_capabilities(),
                    on_disconnect=self._on_platform_disconnect,
                )
                try:
                    link.acquire()
                except PlatformApiError as exc:
                    raise RunnerError(
                        f"cannot control device {self.cfg.robot.id}: "
                        f"{exc.status_code} {exc.code}: {exc.message}"
                    ) from exc
                self._log("info", f"device={self.cfg.robot.id} session={session_id} status=ONLINE")
            elif self.dry_run:
                platform_error = "dry-run (read only)"
            elif self.local:
                platform_error = "local mode"
            elif not self.creds.api_key:
                platform_error = "API key is missing; log in on the devices page"
            elif not self.cfg.robot.id:
                platform_error = "device is not registered; finish setup on the devices page"

            with self._cmd_lock:
                self._link = link
                self._platform_error = platform_error
                self._stop_event = threading.Event()
                self._started = True
                thread = threading.Thread(target=self._loop, name="station-control", daemon=True)
                self._thread = thread
                thread.start()
                if autostart:
                    res = self.command("start")
                    if not res.get("ok"):
                        self._log("warn", f"autostart failed: {res.get('message', 'start refused')}")
            self._start_live()
            return self
        except BaseException:
            try:
                from ..perception import close_state_providers

                close_state_providers(locals().get("state_providers", []))
                self._state_providers = []
            except Exception:  # noqa: BLE001
                pass
            try:
                camera_manager.close()
            except Exception:  # noqa: BLE001
                pass
            if open_driver and drv is not None:
                try:
                    drv.close()
                except Exception:  # noqa: BLE001
                    pass
            with self._cmd_lock:
                self._started = False
                self._thread = None
                self._stop_event = threading.Event()
                self._link = None
                self._drv = None
                self._controller = None
                self._camera_manager = None
                self._state = None
                self._actuation = ()
                self._lock = None
                self._open_driver = False
            try:
                lock.release()
            except Exception:  # noqa: BLE001
                pass
            raise

    def _remote_control_allowed(self) -> bool:
        """Remote Live View control requires a live, unexpired lease and no safe-stop."""
        if self.local:
            return True
        link = self._link
        if link is None or not getattr(link, "connected", False):
            return False
        last = getattr(link, "last_success_at", None)
        if last is None:
            return False
        clock = getattr(link, "clock", None)
        now = clock() if callable(clock) else time.monotonic()
        if now - float(last) > float(self.cfg.station.lease_ttl_s):
            return False
        controller = self._controller
        if controller is not None and controller.state in (
            StationState.SAFE_STOP,
            StationState.ERROR,
        ):
            return False
        return True

    def _live_enabled_effective(self) -> bool:
        if self.live_enabled is not None:
            return bool(self.live_enabled)
        return bool(self.cfg.live.enabled)

    def _start_live(self) -> None:
        from ..station.live import LiveViewBridge

        self.live = None
        self._live_error = ""
        if not self._live_enabled_effective() or self.dry_run:
            return
        if not self.creds.api_key:
            self._live_error = "API key is missing; Live View not started"
            self._log("warn", self._live_error)
            return
        try:
            if self._live_bridge_factory is not None:
                bridge = self._live_bridge_factory(self)
            else:
                bridge = LiveViewBridge(
                    self.cfg,
                    self.creds,
                    driver=self._drv,
                    device_id=self.cfg.robot.id,
                    command_handler=self.command,
                    camera_manager=self._camera_manager,
                    log=lambda level, msg: self._log(level, msg, category=self.log_category),
                    lease_guard=self._remote_control_allowed,
                    prompt_handler=(
                        self._live_prompt if self.cfg.policy.prompt_hot_reload else None
                    ),
                )
            bridge.start()
            self.live = bridge
            self._log("info", f"live view started robot_id={getattr(bridge, 'robot_id', '')}")
        except Exception as exc:  # noqa: BLE001 - Live View must never block the station
            self._live_error = str(exc)
            self._log("warn", f"live view not started: {exc}")

    def live_stats(self) -> dict[str, Any]:
        bridge = self.live
        if bridge is not None:
            try:
                return bridge.stats()
            except Exception as exc:  # noqa: BLE001
                return {"enabled": True, "last_error": str(exc)}
        if self._live_error:
            return {"enabled": True, "connected": False, "error": self._live_error}
        return {"enabled": self._live_enabled_effective(), "connected": False}

    def _reset_episode(self, controller: StationController) -> bool:
        """Generic per-episode hook: resets the policy session and driver episode state."""
        if self.dry_run:
            return False
        policy = self._policy
        reset_policy = getattr(policy, "reset_episode", None)
        if callable(reset_policy):
            try:
                reset_policy()
            except Exception as exc:  # noqa: BLE001
                self._log("warn", f"policy episode reset failed: {exc}")
        state = self._state
        if state is None:
            return False
        try:
            reset = bool(state.reset_episode())
        except Exception as exc:  # noqa: BLE001
            self._log("warn", f"driver episode reset failed: {exc}")
            return False
        if reset:
            self._log("info", "episode reset")
        return reset

    def shutdown(self) -> dict[str, Any]:
        self._stop_event.set()
        bridge = self.live
        self.live = None
        if bridge is not None:
            try:
                bridge.close()
            except Exception as exc:  # noqa: BLE001
                self._log("warn", f"live close warning: {exc}")
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        with self._cmd_lock:
            if not self._started and self._controller is None and self._drv is None:
                return self._result()
            controller = self._controller
            link = self._link
            drv = self._drv
            policy = self._policy
            open_driver = self._open_driver
            lock = self._lock
            if controller is not None and controller.state == StationState.RUNNING:
                try:
                    controller.stop("shutdown")
                except Exception as exc:  # noqa: BLE001
                    self._log("warn", f"stop warning: {exc}")
            elif controller is not None and controller.state == StationState.IDLE and open_driver:
                try:
                    controller.home()
                except Exception as exc:  # noqa: BLE001
                    self._log("warn", f"home warning: {exc}")
            if link is not None:
                try:
                    link.close("OFFLINE")
                except Exception as exc:  # noqa: BLE001
                    self._log("warn", f"link close warning: {exc}")
            if self._camera_manager is not None:
                try:
                    self._camera_manager.close()
                except Exception as exc:  # noqa: BLE001
                    self._log("warn", f"camera manager close warning: {exc}")
            if open_driver and drv is not None:
                try:
                    drv.close()
                except Exception as exc:  # noqa: BLE001
                    self._log("warn", f"driver close warning: {exc}")
            close_policy(policy)
            try:
                from ..perception import close_state_providers

                close_state_providers(self._state_providers)
            except Exception:  # noqa: BLE001
                pass
            self._state_providers = []
            if lock is not None:
                try:
                    lock.release()
                except Exception:  # noqa: BLE001
                    pass
            if controller is not None:
                self._log("info", f"summary {controller.summary()}")
            result = self._result()
            self._started = False
            self._thread = None
            self._controller = None
            self._link = None
            self._drv = None
            self._policy = None
            self._policy_selection = None
            self._lock = None
            self._open_driver = False
            self._state = None
            self._camera_manager = None
            self._actuation = ()
            self._arm_error = ""
            self._platform_disconnect_reason = ""
            self._last_caps_arm_state = ""
            self._policy_postprocess = None
            return result

    def restart(self, *, autostart: bool = False) -> "StationService":
        self.shutdown()
        return self.start(autostart=autostart)

    def _result(self) -> dict[str, Any]:
        controller = self._controller
        link = self._link
        policy = self._policy
        return {
            "exit_code": self._exit_code,
            "session_id": self._session_id,
            "controller": controller.summary() if controller is not None else None,
            "link": {
                "heartbeats": link.heartbeats if link else 0,
                "reconnects": link.reconnects if link else 0,
                "rtt": link.rtt_summary() if link else {},
            },
            "policy": policy_summary(policy),
        }

    # -- commands ------------------------------------------------------------------

    def command(self, action: str, *, selection: Any = None) -> dict[str, Any]:
        action = str(action or "").strip().lower()
        if action not in CONTROL_ACTIONS:
            raise ValueError(f"unknown control action: {action!r} (expected one of {CONTROL_ACTIONS})")
        if action == "estop":
            # Dedicated path: never waits on the control/command lock.
            controller = self._controller
            if controller is None:
                return {"ok": False, "action": action, "state": self.state_value, "message": "controller not ready"}
            controller.emergency_stop("estop")
            self._log("warn", "estop requested")
            return {"ok": True, "action": action, "state": self.state_value, "message": "emergency stop"}
        if selection is not None and action != "start":
            message = "model selection is only valid with start"
            self._log("warn", f"{action} rejected: {message}")
            return {"ok": False, "action": action, "state": self.state_value, "message": message}
        if self.dry_run:
            message = "dry-run: motion commands are disabled"
            self._log("warn", f"{action} rejected: {message}")
            return {"ok": False, "action": action, "state": self.state_value, "message": message}
        with self._cmd_lock:
            if action == "start":
                if self._controller is None:
                    guard = self._start_guard_message()
                    if guard is not None:
                        self._log("warn", guard)
                        return {"ok": False, "action": "start", "state": self.state_value, "message": guard}
                    try:
                        self._open_driver_and_controller()
                    except Exception as exc:  # noqa: BLE001 - arm offline must not stop station
                        message = str(exc) or self._arm_error or "arm not connected"
                        if "arm not ready" not in message and "机械臂" not in message:
                            message = f"机械臂未连接/未使能 (arm not ready): {message}"
                        self._log("error", message)
                        return {
                            "ok": False,
                            "action": "start",
                            "state": self.state_value,
                            "message": message,
                        }
                controller = self._controller
                if controller is None:
                    return {
                        "ok": False,
                        "action": "start",
                        "state": self.state_value,
                        "message": self._arm_error or "controller not ready",
                    }
                return self._cmd_start(controller, selection=selection)
            if action == "home" and self._controller is None:
                # Home is a local safe motion: open the arm driver/controller on demand
                # without requiring a VLA policy model (start still needs the policy).
                guard = self._start_guard_message()
                if guard is not None:
                    self._log("warn", guard)
                    return {
                        "ok": False,
                        "action": action,
                        "state": self.state_value,
                        "message": guard,
                    }
                try:
                    self._open_driver_and_controller()
                except Exception as exc:  # noqa: BLE001 - arm offline must not stop station
                    message = str(exc) or self._arm_error or "arm not connected"
                    if "arm not ready" not in message and "机械臂" not in message:
                        message = f"机械臂未连接/未使能 (arm not ready): {message}"
                    self._log("error", message)
                    return {
                        "ok": False,
                        "action": action,
                        "state": self.state_value,
                        "message": message,
                    }
            controller = self._controller
            if controller is None:
                message = (
                    self._arm_error
                    or self._start_error
                    or "机械臂未连接/未使能 (arm not ready)"
                )
                self._log("warn", f"{action} rejected: {message}")
                return {
                    "ok": False,
                    "action": action,
                    "state": self.state_value,
                    "message": message,
                }
            try:
                if action == "stop":
                    controller.stop("remote stop")
                    self._log("info", "stopped (safe stop)")
                elif action == "home":
                    controller.home()
                    self._log("info", "homed")
                elif action == "reset":
                    controller.reset()
                    self._reset_episode(controller)
                    self._log("info", "reset")
                return {"ok": True, "action": action, "state": self.state_value, "message": action}
            except Exception as exc:  # noqa: BLE001
                self._log("error", f"{action} failed: {exc}")
                return {"ok": False, "action": action, "state": self.state_value, "message": str(exc)}

    # -- point-to-point motion (move_joint / move_pose) -----------------------------

    def _ensure_controller_for_motion(
        self, action: str
    ) -> tuple[StationController | None, dict[str, Any] | None]:
        """Open the arm on demand (like home) before a point-to-point motion."""
        if self._controller is not None:
            return self._controller, None
        guard = self._start_guard_message()
        if guard is not None:
            self._log("warn", guard)
            return None, {
                "ok": False,
                "action": action,
                "state": self.state_value,
                "reason": "platform_not_connected",
                "message": guard,
            }
        try:
            self._open_driver_and_controller()
        except Exception as exc:  # noqa: BLE001 - arm offline must not stop station
            message = str(exc) or self._arm_error or "arm not connected"
            if "arm not ready" not in message and "机械臂" not in message:
                message = f"机械臂未连接/未使能 (arm not ready): {message}"
            self._log("error", message)
            return None, {
                "ok": False,
                "action": action,
                "state": self.state_value,
                "reason": "arm_not_ready",
                "message": message,
            }
        controller = self._controller
        if controller is None:
            message = self._arm_error or self._start_error or "机械臂未连接/未使能 (arm not ready)"
            self._log("warn", f"{action} rejected: {message}")
            return None, {
                "ok": False,
                "action": action,
                "state": self.state_value,
                "reason": "controller_not_ready",
                "message": message,
            }
        return controller, None

    def _measured_joint_q(
        self, controller: StationController, driver: Any
    ) -> list[float] | None:
        indices, _ = controller.joint_layout()
        if not indices:
            return None
        try:
            if hasattr(driver, "read_actuation"):
                _, pos, _ = driver.read_actuation()
            else:  # pragma: no cover - legacy driver
                _, pos, _ = driver.state()
            arr = np.asarray(pos, dtype=np.float64).reshape(-1)
            if arr.size > max(indices) and np.isfinite(arr[indices]).all():
                return [float(v) for v in arr[indices]]
        except Exception:  # noqa: BLE001 - fall back to cached loop state
            pass
        with self._state_lock:
            q = np.asarray(self._q, dtype=np.float64).reshape(-1).copy()
        if q.size == len(controller.actuation):
            vals = q[indices]
        elif q.size == len(indices):
            vals = q
        else:
            return None
        if not np.isfinite(vals).all():
            return None
        return [float(v) for v in vals]

    @staticmethod
    def _normalize_pose(pose: Any) -> tuple[list[float] | None, str]:
        """Normalize a pose argument to ``[x, y, z]`` or ``[x, y, z, roll, pitch, yaw]``."""
        keys = ("x", "y", "z", "roll", "pitch", "yaw")

        def _num(name: str, raw: Any) -> float:
            if isinstance(raw, bool):
                raise ValueError(f"{name} must be a number")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be a number, got {raw!r}") from None
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {raw!r}")
            return value

        try:
            if isinstance(pose, Mapping):
                values: dict[str, Any] = {}
                for key in keys:
                    raw = pose.get(key)
                    if raw is not None:
                        values[key] = raw
                missing = [k for k in ("x", "y", "z") if k not in values]
                if missing:
                    return None, f"pose mapping is missing {missing}"
                rpy = [k for k in ("roll", "pitch", "yaw") if k in values]
                if rpy and len(rpy) != 3:
                    return None, "roll, pitch and yaw must all be provided together"
                pos = [_num(k, values[k]) for k in ("x", "y", "z")]
                if rpy:
                    return pos + [_num(k, values[k]) for k in ("roll", "pitch", "yaw")], ""
                return pos, ""
            if isinstance(pose, (str, bytes)):
                return None, "pose must be a sequence or mapping"
            seq = list(pose)
            if len(seq) not in (3, 6):
                return None, f"pose sequence must have 3 (x,y,z) or 6 (x,y,z,r,p,y) values, got {len(seq)}"
            names = ("x", "y", "z") if len(seq) == 3 else keys
            return [_num(n, v) for n, v in zip(names, seq)], ""
        except TypeError:
            return None, "pose must be a sequence or mapping"
        except ValueError as exc:
            return None, str(exc) or "invalid pose"

    def _pose_ik_failure(self, action: str, exc: PoseIKError) -> dict[str, Any]:
        reason = "pose_ik_unavailable" if exc.reason == "unavailable" else "pose_ik_failed"
        message = f"位姿 IK 失败 ({exc.reason}): {exc.message}"
        self._log("warn", f"{action} failed: {message}")
        ik_error: dict[str, Any] = {"reason": exc.reason, "message": exc.message}
        ik_error.update({k: v for k, v in dict(exc.details).items() if k not in ik_error})
        return {
            "ok": False,
            "action": action,
            "state": self.state_value,
            "reason": reason,
            "message": message,
            "ik_error": ik_error,
        }

    def move_joint(self, joints: Any, *, speed: float | None = None) -> dict[str, Any]:
        """Point-to-point joint-space motion to absolute joint targets (rad)."""
        action = "move_joint"
        if self.dry_run:
            message = "dry-run: motion commands are disabled"
            self._log("warn", f"{action} rejected: {message}")
            return {"ok": False, "action": action, "state": self.state_value, "reason": "dry_run", "message": message}
        with self._cmd_lock:
            controller, failure = self._ensure_controller_for_motion(action)
            if failure is not None:
                return failure
            assert controller is not None
            try:
                result = controller.move_joint(joints, speed=speed, reason="move_joint")
            except Exception as exc:  # noqa: BLE001
                self._log("error", f"move_joint failed: {exc}")
                return {
                    "ok": False,
                    "action": action,
                    "state": self.state_value,
                    "reason": "driver_fault",
                    "message": str(exc),
                }
            out = dict(result)
            out["action"] = action
            if out.get("ok"):
                target = [round(float(v), 6) for v in (out.get("target") or [])]
                self._log("info", f"move_joint target={target} speed={out.get('speed')}")
            else:
                self._log("warn", f"move_joint rejected: {out.get('reason')}: {out.get('message')}")
            return out

    def move_pose(
        self,
        pose: Any,
        *,
        frame: str | None = None,
        speed: float | None = None,
    ) -> dict[str, Any]:
        """Point-to-point Cartesian motion: solve local IK then ramp joints."""
        action = "move_pose"
        if self.dry_run:
            message = "dry-run: motion commands are disabled"
            self._log("warn", f"{action} rejected: {message}")
            return {"ok": False, "action": action, "state": self.state_value, "reason": "dry_run", "message": message}
        normalized, err = self._normalize_pose(pose)
        if normalized is None:
            message = f"invalid pose: {err}"
            self._log("warn", f"{action} rejected: {message}")
            return {"ok": False, "action": action, "state": self.state_value, "reason": "invalid_pose", "message": message}
        with self._cmd_lock:
            controller, failure = self._ensure_controller_for_motion(action)
            if failure is not None:
                return failure
            assert controller is not None
            driver = self._drv
            if driver is None:
                message = self._arm_error or "机械臂未连接/未使能 (arm not ready)"
                self._log("warn", f"{action} rejected: {message}")
                return {"ok": False, "action": action, "state": self.state_value, "reason": "controller_not_ready", "message": message}
            get_solver = getattr(driver, "pose_ik_solver", None)
            solver = None
            solver_error = ""
            if callable(get_solver):
                try:
                    solver = get_solver()
                except Exception as exc:  # noqa: BLE001
                    solver_error = str(exc)
            if solver is None:
                message = "当前驱动/环境不支持位姿 IK (pose_ik_unavailable)"
                if solver_error:
                    message += f": {solver_error}"
                self._log("warn", f"{action} rejected: {message}")
                return {"ok": False, "action": action, "state": self.state_value, "reason": "pose_ik_unavailable", "message": message}

            frames = tuple(str(f) for f in (getattr(solver, "frames", ()) or ()))
            default_frame = getattr(solver, "default_frame", None) or (frames[0] if frames else "tool")
            use_frame = str(frame).strip().lower() if frame is not None else str(default_frame).strip().lower()
            if frames:
                match = next((f for f in frames if f.lower() == use_frame), None)
                if match is None:
                    message = f"unsupported frame {frame!r}; supported frames: {list(frames)}"
                    self._log("warn", f"{action} rejected: {message}")
                    return {"ok": False, "action": action, "state": self.state_value, "reason": "invalid_pose", "message": message}
                use_frame = match

            seed_q = self._measured_joint_q(controller, driver)
            if seed_q is None:
                message = "无法读取当前关节角作为 IK 初值 (joint state unavailable)"
                self._log("warn", f"{action} rejected: {message}")
                return {"ok": False, "action": action, "state": self.state_value, "reason": "controller_not_ready", "message": message}

            orientation = "given"
            pose_vec = list(normalized)
            if len(pose_vec) == 3:
                try:
                    current = solver.fk(seed_q, frame=use_frame)
                except PoseIKError as exc:
                    return self._pose_ik_failure(action, exc)
                except Exception as exc:  # noqa: BLE001
                    return self._pose_ik_failure(action, PoseIKError("no_solution", str(exc)))
                fk_vals = np.asarray(list(current), dtype=np.float64).reshape(-1)
                if fk_vals.size < 6 or not np.isfinite(fk_vals[:6]).all():
                    message = f"当前位姿 FK 结果无效: {list(current)!r}"
                    self._log("warn", f"{action} failed: {message}")
                    return {"ok": False, "action": action, "state": self.state_value, "reason": "pose_ik_failed", "message": message}
                pose_vec = pose_vec[:3] + [float(v) for v in fk_vals[3:6]]
                orientation = "current"

            try:
                ik = solver.solve(pose_vec, seed_q, frame=use_frame)
            except PoseIKError as exc:
                return self._pose_ik_failure(action, exc)
            except Exception as exc:  # noqa: BLE001
                return self._pose_ik_failure(action, PoseIKError("no_solution", str(exc)))

            indices, _ = controller.joint_layout()
            q_solution = [float(v) for v in (getattr(ik, "q", ()) or ())]
            if len(q_solution) != len(indices) or not np.isfinite(np.asarray(q_solution, dtype=np.float64)).all():
                message = f"IK 返回的关节角无效 (expected {len(indices)} finite values, got {q_solution!r})"
                self._log("warn", f"{action} failed: {message}")
                return {"ok": False, "action": action, "state": self.state_value, "reason": "pose_ik_failed", "message": message}
            ik_info: dict[str, Any] = {
                "position_error_m": float(getattr(ik, "position_error_m", 0.0) or 0.0),
                "orientation_error_rad": float(getattr(ik, "orientation_error_rad", 0.0) or 0.0),
                "sigma_min": float(getattr(ik, "sigma_min", 0.0) or 0.0),
                "frame": str(getattr(ik, "frame", use_frame) or use_frame),
            }
            solver_info = getattr(ik, "solver_info", None)
            if solver_info:
                try:
                    ik_info["solver_info"] = dict(solver_info)
                except (TypeError, ValueError):
                    pass
            self._log(
                "info",
                f"move_pose ik pose={[round(v, 6) for v in pose_vec]} frame={use_frame} "
                f"pos_err={ik_info['position_error_m']:.6f}m "
                f"rot_err={ik_info['orientation_error_rad']:.6f}rad "
                f"sigma_min={ik_info['sigma_min']:.6f}",
            )
            try:
                result = controller.move_joint(
                    q_solution,
                    speed=speed,
                    reason="move_pose",
                    pose_meta={"pose": pose_vec, "frame": use_frame, "ik": ik_info},
                )
            except Exception as exc:  # noqa: BLE001
                self._log("error", f"move_pose failed: {exc}")
                return {
                    "ok": False,
                    "action": action,
                    "state": self.state_value,
                    "reason": "driver_fault",
                    "message": str(exc),
                    "pose": pose_vec,
                    "frame": use_frame,
                    "ik": ik_info,
                }
            out: dict[str, Any] = {
                "ok": bool(result.get("ok")),
                "action": action,
                "state": result.get("state", self.state_value),
                "reason": result.get("reason"),
                "message": result.get("message"),
                "pose": pose_vec,
                "frame": use_frame,
                "orientation": orientation,
                "ik": ik_info,
            }
            if out["ok"]:
                out["target"] = result.get("target")
                out["duration_s"] = result.get("duration_s")
                out["speed"] = result.get("speed")
                self._log(
                    "info",
                    f"move_pose target={[round(float(v), 6) for v in (result.get('target') or [])]}",
                )
            else:
                self._log("warn", f"move_pose rejected: {out.get('reason')}: {out.get('message')}")
            return out

    def motion_info(self) -> dict[str, Any]:
        """Compact motion capability/state summary for assistant ``get_status``."""
        cfg = self.cfg
        controller = self._controller
        drv = self._drv
        specs: tuple[Any, ...] = tuple(controller.actuation) if controller is not None else ()

        if not specs:
            if drv is None:
                if self._probe_drv is None:
                    try:
                        self._probe_drv = self._driver_override or create_driver(
                            cfg, read_only=self.dry_run
                        )
                    except Exception:  # noqa: BLE001 - status must never fail
                        self._probe_drv = None
                drv = self._probe_drv
            if drv is not None:
                try:
                    specs = tuple(drv.actuation_spec())
                except Exception:  # noqa: BLE001
                    specs = ()

        indices = [i for i, a in enumerate(specs) if getattr(a, "kind", "joint") == "joint"]
        joint_names = [str(getattr(specs[i], "name", f"joint{i}")) for i in indices]
        joint_limits = [
            [float(getattr(specs[i], "lower", 0.0)), float(getattr(specs[i], "upper", 0.0))]
            for i in indices
        ]
        max_velocities = [
            float(getattr(specs[i], "max_velocity", cfg.station.max_speed)) for i in indices
        ]
        speed_limit = float(cfg.station.max_speed)
        if max_velocities:
            speed_limit = min(speed_limit, min(max_velocities))

        q: list[float] | None = None
        if controller is not None and indices:
            with self._state_lock:
                q_vec = np.asarray(self._q, dtype=np.float64).reshape(-1).copy()
            if q_vec.size == len(specs):
                vals = q_vec[indices]
            elif q_vec.size == len(indices):
                vals = q_vec
            else:
                vals = None
            if vals is not None and np.isfinite(vals).all():
                q = [float(v) for v in vals]

        ctrl_cfg = self._ctrl_cfg
        home_speed = float(
            getattr(ctrl_cfg, "home_speed", None)
            if ctrl_cfg is not None
            else getattr(cfg.station, "home_speed", ControlConfig().home_speed)
        )
        info: dict[str, Any] = {
            "dry_run": self.dry_run,
            "joint_names": joint_names,
            "q": q,
            "joint_limits": joint_limits,
            "speed_limit": speed_limit,
            "default_speed": float(min(home_speed, cfg.station.max_speed)),
        }
        guard = self._start_guard_message()
        can_move = (not self.dry_run) and (controller is not None or guard is None)

        solver = None
        if drv is not None:
            get_solver = getattr(drv, "pose_ik_solver", None)
            if callable(get_solver):
                try:
                    solver = get_solver()
                except Exception:  # noqa: BLE001
                    solver = None
        pose_ik_available = False
        pose_frames: list[str] = []
        default_frame: str | None = None
        if solver is not None:
            pose_frames = [str(f) for f in (getattr(solver, "frames", ()) or ())]
            default_frame = getattr(solver, "default_frame", None) or (
                pose_frames[0] if pose_frames else None
            )
            probe = getattr(solver, "available", None)
            if callable(probe):
                try:
                    ok, _reason = probe()
                    pose_ik_available = bool(ok)
                except Exception:  # noqa: BLE001
                    pose_ik_available = False
            else:
                pose_ik_available = True

        end_effector: dict[str, Any] | None = None
        if pose_ik_available and solver is not None and q is not None and len(q) == len(joint_names):
            try:
                fk_vals = [float(v) for v in solver.fk(q, frame=default_frame)]
                if len(fk_vals) >= 6 and np.isfinite(fk_vals[:6]).all():
                    end_effector = {"frame": default_frame, "pose": fk_vals[:6]}
            except Exception:  # noqa: BLE001
                end_effector = None

        info.update(
            {
                "pose_ik_available": bool(pose_ik_available),
                "pose_frames": pose_frames,
                "pose_default_frame": default_frame,
                "end_effector": end_effector,
                "can_move_joint": bool(can_move and bool(indices)),
                "can_move_pose": bool(can_move and pose_ik_available),
            }
        )
        return info

    # -- postprocess tooling / model list -------------------------------------------

    def _device_id(self) -> str:
        return (self.cfg.robot.id or self.cfg.robot.serial or "local").strip() or "local"

    def _live_prompt(self, prompt: str) -> bool:
        """Hot-updates the running policy's prompt; False keeps the legacy stop behaviour."""
        if not self.cfg.policy.prompt_hot_reload:
            return False
        policy = self._policy
        if policy is None:
            return False
        config = getattr(policy, "embodiment_config", None)
        if isinstance(config, Mapping) and (
            config.get("prompt_immutable") is True or config.get("prompt_fixed") is True
        ):
            return False
        set_task = getattr(policy, "set_task", None)
        if not callable(set_task):
            return False
        try:
            set_task(prompt)
        except Exception as exc:  # noqa: BLE001
            self._log("warn", f"prompt update failed: {exc}")
            return False
        self._log("info", f"prompt updated: {str(prompt or '')[:80]}")
        return True

    def _actuator_info(self) -> tuple[list[str], list[list[float]] | None]:
        controller = self._controller
        if controller is not None:
            names = [str(getattr(a, "name", f"actuator{i}")) for i, a in enumerate(controller.actuation)]
            limits = [[float(controller.limits[i, 0]), float(controller.limits[i, 1])] for i in range(controller.actuator_count)]
            return names, limits
        if self._actuation:
            names = [str(getattr(a, "name", f"actuator{i}")) for i, a in enumerate(self._actuation)]
            limits = [[float(a.lower), float(a.upper)] for a in self._actuation]
            return names, limits
        drv = self._probe_drv
        owned = False
        if drv is None:
            try:
                drv = self._driver_override or create_driver(self.cfg, read_only=True)
                owned = self._driver_override is None
                self._probe_drv = drv
            except Exception:  # noqa: BLE001
                drv = None
        specs = ()
        if drv is not None:
            try:
                specs = tuple(drv.actuation_spec())
            except Exception:  # noqa: BLE001
                specs = ()
        _ = owned
        if specs:
            return (
                [str(getattr(a, "name", f"actuator{i}")) for i, a in enumerate(specs)],
                [[float(a.lower), float(a.upper)] for a in specs],
            )
        return [], None

    def _model_postprocess_defaults(self, checkpoint: str | None) -> dict[str, Any] | None:
        policy = self._policy
        if policy is not None and getattr(policy, "model_postprocess", None):
            return dict(policy.model_postprocess)
        if not checkpoint or not self.creds.api_key:
            return None
        try:
            settings = policy_settings(self.cfg, self.creds)
            extras = fetch_contract_extras(settings, checkpoint)
        except Exception:  # noqa: BLE001
            return None
        post = extras.get("postprocess") if isinstance(extras, Mapping) else None
        return dict(post) if isinstance(post, Mapping) else None

    def _postprocess_summary(self) -> dict[str, Any]:
        resolved = self._policy_postprocess
        if resolved is None:
            names, limits = self._actuator_info()
            try:
                resolved = resolve_postprocess(
                    self.cfg,
                    actuators=names or None,
                    limits=limits,
                    checkpoint=self.cfg.policy.checkpoint,
                    model_defaults=getattr(self._policy, "model_postprocess", None),
                    device_id=self._device_id(),
                )
            except Exception:  # noqa: BLE001
                resolved = {"effective": {}, "sources": {}, "warnings": [], "errors": [], "calibrated_at": None}
        sources = dict(resolved.get("sources", {}))
        return {
            "effective": resolved.get("effective", {}),
            "sources": sources,
            "source": sources,
            "calibrated_at": resolved.get("calibrated_at"),
            "calibration_valid": resolved.get("calibration_valid", False),
            "warnings": list(resolved.get("warnings", [])),
            "errors": list(resolved.get("errors", [])),
        }

    def postprocess_info(self, *, checkpoint: str | None = None) -> dict[str, Any]:
        names, limits = self._actuator_info()
        cp = checkpoint or (
            self._policy_selection.checkpoint
            if self._policy_selection is not None and self._policy_selection.checkpoint
            else self.cfg.policy.checkpoint
        )
        model_defaults = self._model_postprocess_defaults(cp)
        resolved = resolve_postprocess(
            self.cfg,
            actuators=names or None,
            limits=limits,
            checkpoint=cp,
            model_defaults=model_defaults,
            device_id=self._device_id(),
        )
        actuators = []
        for i, name in enumerate(names):
            spec = self._actuation[i] if i < len(self._actuation) else None
            actuators.append(
                {
                    "name": name,
                    "kind": str(getattr(spec, "kind", "joint")) if spec is not None else "joint",
                    "limits": limits[i] if limits and i < len(limits) else None,
                }
            )
        calibration = resolved.get("calibration") or {}
        return {
            "ok": not resolved["errors"],
            "checkpoint": cp,
            "device_id": self._device_id(),
            "effective": resolved["effective"],
            "sources": resolved["sources"],
            "model_defaults": resolved["model_defaults"],
            "station": resolved["station"],
            "calibration": {
                "present": bool(calibration),
                "valid": bool(resolved["calibration_valid"]),
                "invalid_reason": resolved.get("calibration_invalid_reason", ""),
                "level_offset": calibration.get("level_offset") if calibration else None,
                "calibrated_at": calibration.get("calibrated_at") if calibration else None,
                "checkpoint": calibration.get("checkpoint") if calibration else None,
                "stddev": calibration.get("stddev") if calibration else None,
                "actuators": calibration.get("actuators") if calibration else None,
            },
            "calibrated_at": resolved.get("calibrated_at"),
            "warnings": resolved["warnings"],
            "errors": resolved["errors"],
            "actuators": actuators,
            "state": self.state_value,
            "dry_run": self.dry_run,
        }

    def update_postprocess(self, payload: Mapping[str, Any] | None) -> dict[str, Any]:
        controller = self._controller
        if controller is not None and controller.state in (
            StationState.RUNNING,
            StationState.ERROR,
            StationState.SWITCHING,
            StationState.STOPPING,
        ):
            raise RunnerError(
                f"controller is {controller.state.value}; stop before changing policy postprocess"
            )
        if isinstance(payload, Mapping) and "postprocess" in payload:
            post = payload.get("postprocess")
        else:
            post = payload
        if post is not None and not isinstance(post, Mapping):
            raise ConfigError("postprocess payload must be a mapping or null")
        if post is None:
            post_dict = None
        else:
            existing = (
                dict(self.cfg.policy.postprocess)
                if isinstance(self.cfg.policy.postprocess, Mapping)
                else {}
            )
            post_dict = _deep_merge(existing, dict(post)) if existing else copy.deepcopy(dict(post))
        validate_postprocess_config(post_dict)
        names, _limits = self._actuator_info()
        if post_dict is not None and names:
            window = post_dict.get("window")
            if isinstance(window, Mapping):
                width = len(window.get("ready") or [])
                if width != len(names):
                    raise ConfigError(
                        f"postprocess window width {width} does not match actuator count {len(names)}"
                    )
            offset = post_dict.get("level_offset")
            if isinstance(offset, (list, tuple)) and len(offset) != len(names):
                raise ConfigError(
                    f"postprocess level_offset length {len(offset)} does not match actuator count {len(names)}"
                )
        new_cfg = copy.deepcopy(self.cfg)
        new_cfg.policy.postprocess = post_dict
        validate_station_config(new_cfg)
        if self.cfg_path is not None:
            save_station_config(new_cfg, self.cfg_path)
        self.cfg = new_cfg
        if controller is not None:
            ctrl_cfg = control_config(
                self.cfg,
                actuators=names or None,
                limits=_limits,
                checkpoint=self.cfg.policy.checkpoint,
                model_defaults=getattr(self._policy, "model_postprocess", None),
            )
            controller.postprocess_ready = (
                np.asarray(ctrl_cfg.postprocess_ready, dtype=np.float64)
                if ctrl_cfg.postprocess_ready is not None
                else None
            )
            controller.postprocess_span = (
                np.asarray(ctrl_cfg.postprocess_span, dtype=np.float64)
                if ctrl_cfg.postprocess_span is not None
                else None
            )
            controller.postprocess_max_speed = ctrl_cfg.postprocess_max_speed
            controller.postprocess_level_offset = np.asarray(
                ctrl_cfg.postprocess_level_offset, dtype=np.float64
            )
        self._policy_postprocess = resolve_postprocess(
            self.cfg,
            actuators=names or None,
            limits=_limits,
            checkpoint=self.cfg.policy.checkpoint,
            model_defaults=getattr(self._policy, "model_postprocess", None),
            device_id=self._device_id(),
        )
        self._log("info", "policy postprocess updated")
        return self.postprocess_info()

    def import_postprocess_defaults(self, checkpoint: str | None = None, *, write: bool = False) -> dict[str, Any]:
        cp = checkpoint or self.cfg.policy.checkpoint
        defaults = self._model_postprocess_defaults(cp)
        if not defaults:
            return {
                "ok": False,
                "error": f"model {cp!r} declares no postprocess defaults",
                "model_defaults": None,
                "checkpoint": cp,
            }
        if write:
            info = self.update_postprocess(defaults)
            return {"ok": True, "written": True, "model_defaults": defaults, "postprocess": info}
        return {"ok": True, "written": False, "model_defaults": defaults, "checkpoint": cp}

    def delete_postprocess_calibration(self) -> dict[str, Any]:
        removed = delete_calibration(self._device_id())
        self._policy_postprocess = None
        self._log("info", f"postprocess calibration removed device={self._device_id()} removed={removed}")
        return {
            "ok": True,
            "deleted": bool(removed),
            "device_id": self._device_id(),
            "postprocess": self.postprocess_info(),
        }

    def calibrate_postprocess(
        self,
        duration_s: float = 3.0,
        *,
        apply: bool = False,
        dry_preview: bool = False,
        checkpoint: str | None = None,
    ) -> dict[str, Any]:
        duration_s = float(duration_s)
        if self.dry_run:
            return {"ok": False, "error": "dry-run: postprocess calibration is disabled", "aborted": False}
        if duration_s <= 0 or duration_s > 60:
            return {"ok": False, "error": "duration_s must be in (0, 60]", "aborted": False}
        with self._cmd_lock:
            if self._controller is None:
                guard = self._start_guard_message()
                if guard is not None:
                    return {"ok": False, "error": guard, "aborted": False}
                try:
                    self._open_driver_and_controller()
                except Exception as exc:  # noqa: BLE001
                    return {"ok": False, "error": str(exc), "aborted": False}
            controller = self._controller
            driver = self._drv
            if controller is None or driver is None:
                return {"ok": False, "error": "controller not ready", "aborted": False}
            if controller.state not in (StationState.IDLE, StationState.SAFE_STOP):
                return {
                    "ok": False,
                    "error": f"controller is {controller.state.value}; stop before calibration",
                    "aborted": False,
                }
            names = [
                str(getattr(a, "name", f"actuator{i}"))
                for i, a in enumerate(controller.actuation)
            ]
            limits = [
                [float(controller.limits[i, 0]), float(controller.limits[i, 1])]
                for i in range(controller.actuator_count)
            ]
            cp = (
                checkpoint
                or (
                    self._policy_selection.checkpoint
                    if self._policy_selection is not None and self._policy_selection.checkpoint
                    else None
                )
                or self.cfg.policy.checkpoint
            )
            resolved = resolve_postprocess(
                self.cfg,
                actuators=names,
                limits=limits,
                checkpoint=cp,
                model_defaults=getattr(self._policy, "model_postprocess", None),
                device_id=self._device_id(),
            )
            if resolved["errors"]:
                return {"ok": False, "error": "; ".join(resolved["errors"]), "aborted": False}
            effective = resolved["effective"]
            window = effective.get("window") if isinstance(effective.get("window"), Mapping) else {}
            if not window or window.get("ready") is None or window.get("span") is None:
                return {
                    "ok": False,
                    "error": "policy.postprocess.window is not configured",
                    "aborted": False,
                }
            dim = controller.actuator_count
            ready_arr = np.asarray(window["ready"], dtype=np.float64)
            span_arr = np.asarray(window["span"], dtype=np.float64)
            if ready_arr.shape != (dim,) or span_arr.shape != (dim,):
                return {"ok": False, "error": "postprocess window width mismatch", "aborted": False}
            original_offset = controller.postprocess_level_offset.copy()
            previous = (
                [float(v) for v in original_offset]
                if original_offset.size
                else [float(v) for v in (effective.get("level_offset") or [0.0] * dim)]
            )
            original_state = controller.state
            original_reason = controller.reason
            saved = {
                "target": controller.target.copy(),
                "hold_target": controller.hold_target.copy(),
                "filtered": controller._filtered_target.copy(),
                "slew_state": getattr(controller, "_slew_state", controller.target).copy(),
                "feedback": controller.last_action_feedback.copy(),
                "last_action": controller.last_contract_action.copy(),
                "last_tick": controller.last_tick,
                "last_command": controller.last_command,
            }
            start_gen = controller._estop_generation
            controller.postprocess_level_offset = np.zeros(dim, dtype=np.float64)
            controller.chunk_player.reset()
            controller._filtered_target = controller.ready.copy()
            if hasattr(controller, "_slew_state"):
                controller._slew_state = controller.ready.copy()
            controller.target = controller.ready.copy()
            samples: list[np.ndarray] = []
            commands: list[np.ndarray] = []
            aborted = ""
            try:
                vel = min(float(controller.cfg.home_speed), float(controller.cfg.max_speed))
                ramp = getattr(driver, "ramp_to_actuation", None)
                if callable(ramp):
                    ramp(controller.ready, max_vel=vel)
                else:  # pragma: no cover - legacy joint-only driver
                    driver.ramp_to(controller.ready[: controller.joint_count], max_vel=vel)
                if controller._estop_generation != start_gen or controller.state != original_state:
                    aborted = "interrupted during ramp (estop or state change)"
                if not aborted:
                    period = 1.0 / max(float(controller.cfg.control_hz), 1.0)
                    started = time.monotonic()
                    next_t = started
                    while time.monotonic() - started < duration_s:
                        if controller._estop_generation != start_gen or controller.state != original_state:
                            aborted = "aborted by emergency stop/state change"
                            break
                        fault = getattr(driver, "fault_reason", None)
                        if fault:
                            aborted = f"driver fault: {fault}"
                            break
                        now = time.monotonic()
                        controller._apply_contract_action(
                            np.zeros(dim, dtype=np.float64), speed_scale=1.0, now=now
                        )
                        tick = getattr(driver, "tick", None)
                        if callable(tick):
                            try:
                                tick()
                            except Exception:  # noqa: BLE001
                                pass
                        if controller._estop_generation != start_gen or controller.state != original_state:
                            aborted = "aborted by emergency stop/state change"
                            break
                        if hasattr(driver, "read_actuation"):
                            _, pos, _ = driver.read_actuation()
                        else:  # pragma: no cover
                            _, pos, _ = driver.state()
                        pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
                        if pos_arr.shape != (dim,):
                            raise RuntimeError(f"driver state width {pos_arr.size} != {dim}")
                        samples.append(pos_arr.copy())
                        commands.append(controller.target.copy())
                        next_t += period
                        delay = next_t - time.monotonic()
                        if delay > 0:
                            time.sleep(min(delay, period))
            except Exception as exc:  # noqa: BLE001
                aborted = f"calibration error: {exc}"
            controller.postprocess_level_offset = original_offset
            if aborted:
                self._restore_calibration_runtime(
                    controller, saved, original_state, original_reason, interrupted=True
                )
                self._log("warn", f"postprocess calibration aborted: {aborted}")
                return {
                    "ok": False,
                    "error": aborted,
                    "aborted": True,
                    "level_offset": [],
                    "stddev": [],
                    "duration_s": duration_s,
                    "samples": len(samples),
                    "previous": previous,
                    "checkpoint": cp,
                    "applied": False,
                }
            if not samples:
                self._restore_calibration_runtime(
                    controller, saved, original_state, original_reason, interrupted=False
                )
                return {
                    "ok": False,
                    "error": "no samples collected",
                    "aborted": False,
                    "level_offset": [],
                    "stddev": [],
                    "duration_s": duration_s,
                    "samples": 0,
                    "previous": previous,
                    "checkpoint": cp,
                    "applied": False,
                }
            count = len(samples)
            start = int(count * 0.3) if count >= 3 else 0
            if start >= count:
                start = count - 1
            measured = np.vstack(samples[start:])
            commanded = np.vstack(commands[start:])
            diff = measured - commanded
            mean = diff.mean(axis=0)
            std = diff.std(axis=0, ddof=1) if len(diff) > 1 else np.zeros(dim, dtype=np.float64)
            guard_errors: list[str] = []
            for i in range(dim):
                limit_offset = min(0.2, float(span_arr[i]) / 2.0)
                if abs(float(mean[i])) > limit_offset + 1e-12:
                    guard_errors.append(
                        f"{names[i]}: |level_offset| {abs(float(mean[i])):.4f} exceeds guard {limit_offset:.4f}"
                    )
                if float(std[i]) > 0.02 + 1e-12:
                    guard_errors.append(
                        f"{names[i]}: stddev {float(std[i]):.4f} exceeds threshold 0.0200"
                    )
            result: dict[str, Any] = {
                "ok": not guard_errors,
                "level_offset": [float(v) for v in mean],
                "stddev": [float(v) for v in std],
                "duration_s": duration_s,
                "samples": int(len(diff)),
                "previous": previous,
                "checkpoint": cp,
                "applied": False,
                "dry_preview": bool(dry_preview),
            }
            if guard_errors:
                result["error"] = "; ".join(guard_errors)
                self._log("warn", f"postprocess calibration rejected: {result['error']}")
            elif apply and not dry_preview:
                calibration = {
                    "checkpoint": cp,
                    "actuators": names,
                    "level_offset": result["level_offset"],
                    "ready_span_digest": calibration_digest(
                        names, ready_arr.tolist(), span_arr.tolist()
                    ),
                    "calibrated_at": _utc_iso(time.time()),
                    "stddev": result["stddev"],
                    "notes": f"calibrated duration_s={duration_s} samples={len(diff)}",
                }
                save_calibration(self._device_id(), calibration)
                controller.postprocess_level_offset = mean.copy()
                self._policy_postprocess = resolve_postprocess(
                    self.cfg,
                    actuators=names,
                    limits=limits,
                    checkpoint=cp,
                    model_defaults=getattr(self._policy, "model_postprocess", None),
                    device_id=self._device_id(),
                )
                result["applied"] = True
                result["calibrated_at"] = calibration["calibrated_at"]
                self._log(
                    "info",
                    f"postprocess calibration saved device={self._device_id()} "
                    f"level_offset={[round(float(v), 6) for v in mean]} "
                    f"stddev={[round(float(v), 6) for v in std]}",
                )
            else:
                self._log(
                    "info",
                    f"postprocess calibration preview level_offset="
                    f"{[round(float(v), 6) for v in mean]} "
                    f"stddev={[round(float(v), 6) for v in std]}",
                )
            if not result["ok"] or not (apply and not dry_preview):
                # Restore runtime targets; keep any currently applied calibration offset.
                if apply and not dry_preview:
                    pass
                else:
                    pass
            self._restore_calibration_runtime(
                controller, saved, original_state, original_reason, interrupted=False
            )
            return result

    @staticmethod
    def _restore_calibration_runtime(
        controller: StationController,
        saved: Mapping[str, Any],
        original_state: StationState,
        original_reason: str,
        *,
        interrupted: bool,
    ) -> None:
        if interrupted:
            # Emergency stop/state change already put the controller in a safe state; do not
            # overwrite that state or drive motors.
            return
        del saved
        controller.target = controller.ready.copy()
        controller.hold_target = controller.ready.copy()
        controller._filtered_target = controller.ready.copy()
        if hasattr(controller, "_slew_state"):
            controller._slew_state = controller.ready.copy()
        controller.last_action_feedback = controller.ready.copy()
        controller.last_contract_action[:] = 0.0
        now = time.monotonic()
        controller.last_tick = now
        controller.last_command = now
        controller.chunk_player.reset()
        controller.state = original_state
        controller.reason = original_reason

    def _list_dream_models(self):
        from ..settings import ensure_dream_importable

        settings = policy_settings(self.cfg, self.creds)
        ensure_dream_importable()
        settings.apply_environment()
        import importlib

        try:
            dream = importlib.import_module("dream")
        except ImportError as exc:
            raise RunnerError(f"dreamlabs-client is not installed: {exc}") from exc
        models_mod = getattr(dream, "models", None)
        if models_mod is None:
            try:
                models_mod = importlib.import_module("dream.models")
            except Exception:  # noqa: BLE001
                models_mod = None
        if models_mod is not None and callable(getattr(models_mod, "list_models", None)):
            return models_mod.list_models(api_key=settings.api_key)
        client = dream.DreamClient(api_key=settings.api_key)
        try:
            return client.get_models()
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass

    def _models_failure(self, exc: Exception) -> dict[str, Any]:
        current = (
            self._policy_selection.checkpoint
            if self._policy_selection is not None and self._policy_selection.checkpoint
            else self._default_checkpoint() or ""
        )
        kind = type(exc).__name__
        status = getattr(exc, "status", None)
        code = getattr(exc, "code", None)
        message = str(exc)
        lowered = f"{kind} {message}".lower()
        if "auth" in lowered or "forbidden" in lowered or "key" in lowered and "unknown" in lowered:
            err_type = "auth"
        elif "timeout" in lowered or "connect" in lowered or "unreach" in lowered or "transport" in lowered:
            err_type = "unreachable"
        else:
            err_type = "platform_error"
        return {
            "ok": False,
            "models": [],
            "current": current,
            "error": {"type": err_type, "exception": kind, "status": status, "code": code, "message": message},
        }

    def list_models(
        self, *, include_all: bool = False, refresh: bool = False
    ) -> dict[str, Any]:
        current = (
            self._policy_selection.checkpoint
            if self._policy_selection is not None and self._policy_selection.checkpoint
            else self._default_checkpoint() or ""
        )
        if not self.creds.api_key:
            return {
                "ok": False,
                "models": [],
                "current": current,
                "error": {"type": "auth", "exception": "CredentialsMissing", "status": None, "code": None, "message": "API key is missing; log in first"},
            }
        now = time.monotonic()
        entries: list[dict[str, Any]] | None = None
        if not refresh and self._models_cache is not None:
            ts, cached = self._models_cache
            if now - ts < 30.0:
                entries = copy.deepcopy(cached.get("entries") or [])
        if entries is None:
            try:
                records = self._list_dream_models()
            except Exception as exc:  # noqa: BLE001
                return self._models_failure(exc)
            entries = self._score_models(records)
            self._models_cache = (now, {"entries": copy.deepcopy(entries)})
        models: list[dict[str, Any]] = []
        for entry in entries:
            item = dict(entry)
            item["current"] = bool(item.get("id") == current)
            included = bool(item.pop("_included", True))
            if include_all or included:
                models.append(item)
        return {"ok": True, "models": models, "current": current, "error": None}

    def _score_models(self, records: Any) -> list[dict[str, Any]]:
        try:
            drv = self._controller.driver if self._controller is not None else None
        except Exception:  # noqa: BLE001
            drv = None
        owned_driver = False
        if drv is None:
            try:
                drv = self._driver_override or self._probe_drv or create_driver(self.cfg, read_only=True)
                if self._driver_override is None and self._probe_drv is None:
                    owned_driver = True
                    self._probe_drv = drv
            except Exception:  # noqa: BLE001
                drv = None
        actuation: tuple[Any, ...] = ()
        if drv is not None:
            try:
                actuation = tuple(drv.actuation_spec())
            except Exception:  # noqa: BLE001
                actuation = ()
        if not actuation and self._actuation:
            actuation = tuple(self._actuation)
        names, limits = self._actuator_info()
        state_resolver = None
        if drv is not None:
            try:
                state_resolver = StateResolver(
                    drv, actuation=actuation, providers=self._state_providers
                )
            except Exception:  # noqa: BLE001
                state_resolver = None
        entries: list[dict[str, Any]] = []
        for record in records or ():
            rid = str(getattr(record, "id", "") or "")
            if not rid:
                continue
            owner = str(getattr(record, "owner", "") or "")
            base_model = str(getattr(record, "base_model", "") or "")
            embodiment = getattr(record, "embodiment", None)
            servable = bool(getattr(record, "servable", False))
            contract = getattr(record, "embodiment_config", None)
            if not isinstance(contract, Mapping):
                contract = None
            action_space = "joint"
            if isinstance(contract, Mapping):
                try:
                    from ..station.tasks import parse_action_spans

                    spans = parse_action_spans(contract)
                    if any(
                        name == "eef_xyz" or name.endswith("_eef_xyz")
                        for name, _s, _e in spans
                    ):
                        action_space = "eef"
                except Exception:  # noqa: BLE001
                    pass
            action_hz = getattr(record, "action_hz", None)
            action_hz = float(action_hz) if isinstance(action_hz, (int, float)) and not isinstance(action_hz, bool) and action_hz > 0 else float(self.cfg.policy.action_hz)
            reasons: list[str] = []
            warnings: list[str] = []
            report: dict[str, Any] = {"ok": False, "errors": [], "warnings": []}
            solver = None
            if action_space == "eef" and drv is not None:
                get_solver = getattr(drv, "pose_ik_solver", None)
                if callable(get_solver):
                    try:
                        solver = get_solver()
                    except Exception:  # noqa: BLE001
                        solver = None
            model_state_resolver = state_resolver
            if contract is None:
                reasons.append("model has no embodiment_config")
            else:
                if action_space == "eef" and solver is not None:
                    try:
                        from ..station.eef import EefStateProvider, EefToJointMap
                        from ..station.tasks import parse_action_spans

                        mapper = EefToJointMap(
                            solver,
                            actuation,
                            action_spans=parse_action_spans(contract),
                            eef_cfg=getattr(self.cfg.policy, "eef", None),
                        )
                        model_state_resolver = StateResolver(
                            drv,
                            actuation=actuation,
                            providers=[*self._state_providers, EefStateProvider(drv, mapper)],
                        )
                    except Exception:  # noqa: BLE001
                        model_state_resolver = state_resolver
                resolver = ContractResolver(
                    self.cfg,
                    drv,
                    model_state_resolver,
                    self._camera_manager,
                    actuation_spec=actuation,
                    ready=None,
                )
                try:
                    report = resolver.report(
                        None,
                        embodiment_config=contract,
                        model=record,
                        action_space=action_space,
                        action_hz=action_hz,
                    )
                except Exception as exc:  # noqa: BLE001
                    report = {"ok": False, "errors": [str(exc)], "warnings": []}
                reasons.extend(report.get("errors") or [])
                warnings.extend(report.get("warnings") or [])
            if not servable:
                reasons.insert(0, "not servable")
            if action_space == "eef" and drv is not None and solver is None:
                reasons.append("driver has no local pose IK solver (action_space eef)")
            # video roles / camera availability
            from ..config import video_role_map

            role_map = video_role_map(self.cfg)
            roles: list[str] = []
            if isinstance(contract, Mapping) and isinstance(contract.get("video"), Mapping):
                roles = [str(r) for r in contract["video"].keys()]
            elif isinstance(getattr(record, "cameras", None), (list, tuple)):
                roles = [str(r) for r in getattr(record, "cameras") or ()]
            cameras = [
                {
                    "role": role,
                    "configured": role in role_map,
                    "camera": role_map.get(role),
                }
                for role in roles
            ]
            compatible = bool(servable and report.get("ok") and not reasons)
            if not reasons:
                reasons = []
            included = bool(servable and compatible_embodiment(embodiment, self.cfg.robot.embodiment))
            entries.append(
                {
                    "id": rid,
                    "owner": owner,
                    "base_model": base_model,
                    "embodiment": embodiment,
                    "servable": servable,
                    "cameras": cameras,
                    "compatible": compatible,
                    "reasons": reasons,
                    "warnings": warnings,
                    "action_space": action_space,
                    "action_hz": action_hz,
                    "current": False,
                    "parts_withheld": bool(getattr(record, "parts_withheld", False)),
                    "_included": included,
                }
            )
        _ = owned_driver, names, limits
        return entries

    # -- model selection / switching ------------------------------------------------

    @staticmethod
    def _parse_selection(selection: Any) -> PolicySelection | None:
        parsed = selection_from_any(selection)
        if parsed is None:
            return None
        checkpoint_raw = parsed.checkpoint
        if checkpoint_raw is not None:
            if not isinstance(checkpoint_raw, str):
                raise ValueError("invalid checkpoint: expected a string")
            checkpoint = checkpoint_raw.strip()
            if not checkpoint:
                raise ValueError("invalid checkpoint: empty")
            if len(checkpoint) > CHECKPOINT_MAX_CHARS:
                raise ValueError(
                    f"invalid checkpoint: longer than {CHECKPOINT_MAX_CHARS} characters"
                )
        else:
            checkpoint = None
        action_space = parsed.action_space
        if action_space is not None:
            if not isinstance(action_space, str):
                raise ValueError("invalid action_space: expected 'eef', 'joint' or None")
            action_space = action_space.strip()
            if action_space not in ACTION_SPACES:
                raise ValueError(
                    f"invalid action_space {parsed.action_space!r}: expected one of {ACTION_SPACES}"
                )
        if checkpoint is None:
            if action_space is not None:
                raise ValueError("invalid model selection: action_space requires a checkpoint")
            return None
        return PolicySelection(checkpoint=checkpoint, action_space=action_space)

    def _default_checkpoint(self) -> str | None:
        return (
            (self.cfg.policy.checkpoint or "").strip()
            or (self.cfg.live.model or "").strip()
            or None
        )

    def _selection_matches_current(self, selection: PolicySelection) -> bool:
        current = self._policy_selection
        if current is None:
            return False
        if selection.checkpoint != current.checkpoint:
            return False
        return selection.effective_action_space == current.effective_action_space

    @staticmethod
    def _factory_accepts_selection(factory: Callable[..., Any]) -> bool:
        try:
            signature = inspect.signature(factory)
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

    def _open_selected_policy(self, controller: StationController, selection: PolicySelection) -> Any:
        factory = self._policy_factory_override
        if factory is not None:
            if self._factory_accepts_selection(factory):
                return factory(selection=selection)
            # Legacy zero-argument factories can only run the station's configured model.
            fallback = self._default_checkpoint()
            if selection.checkpoint != fallback or selection.effective_action_space != "joint":
                raise PolicyCompatibilityError(
                    "station policy factory does not support model selection: "
                    f"requested checkpoint {selection.checkpoint!r} "
                    f"action_space {selection.action_space!r}"
                )
            return factory()
        return create_policy(
            self.cfg,
            self.creds,
            controller.ready,
            selection=selection,
            registry=self._policy_registry,
            actuation_spec=self._actuation,
            action_width=controller.action_dim,
            camera_manager=self._camera_manager,
            driver=controller.driver,
        )

    def _prepare_policy(
        self,
        controller: StationController,
        policy: Any,
        selection: PolicySelection | None = None,
    ) -> None:
        """Contract preflight and controller wiring."""
        state_resolver = self._state
        resolver = ContractResolver(
            self.cfg,
            controller.driver,
            state_resolver,
            self._camera_manager,
            actuation_spec=self._actuation or controller.actuation,
            ready=controller.ready,
        )
        config = getattr(policy, "embodiment_config", None)
        if not isinstance(config, Mapping):
            config = getattr(self.cfg.policy, "embodiment_config", None)
        if not isinstance(config, Mapping):
            config = legacy_embodiment_config(
                self.cfg.policy.observation_schema,
                self.cfg.policy.action_schema,
                controller.action_dim,
                joint_count=controller.joint_count,
            )
        space = (
            getattr(policy, "action_space", None)
            or (selection.effective_action_space if selection is not None else None)
            or getattr(self.cfg.policy, "action_space", "joint")
            or "joint"
        )
        # EEF observation state parts come from local FK through the driver solver.
        if space == "eef" and state_resolver is not None:
            mapper = getattr(policy, "eef_mapper", None)
            if mapper is not None:
                try:
                    from ..station.eef import EefStateProvider

                    providers = getattr(state_resolver, "providers", [])
                    if any(getattr(p, "name", None) == "eef" for p in providers):
                        state_resolver.providers[:] = [
                            p for p in providers if getattr(p, "name", None) != "eef"
                        ]
                        state_resolver._provider_parts_cache = None
                    state_resolver.add_provider(EefStateProvider(controller.driver, mapper))
                    for warning in state_resolver.load_warnings:
                        self._log("warn", warning)
                except Exception as exc:  # noqa: BLE001
                    self._log("warn", f"eef state provider unavailable: {exc}")
        result = resolver.preflight(
            policy,
            embodiment_config=config,
            action_space=space,
            action_hz=getattr(policy, "action_hz", None) or self.cfg.policy.action_hz,
        )
        extra_required = getattr(policy, "required_state_parts", None)
        if callable(extra_required):
            extra_required = extra_required()
        if extra_required:
            missing = state_resolver.missing_parts(list(extra_required))
            if missing:
                result.missing_parts = sorted(set(result.missing_parts) | set(missing))
                result.errors.append(
                    f"driver cannot provide state part(s) {missing} required by the model"
                )
                result.ok = False
        # trained_inputs warnings (fine-tune camera aspect / prompt drift; warn only).
        trained_warnings: list[str] = []
        trained = getattr(policy, "trained_inputs", None)
        if not trained and getattr(self, "creds", None) and self.creds.api_key:
            settings = policy_settings(self.cfg, self.creds)
            trained = fetch_trained_inputs(settings, getattr(policy, "checkpoint", "") or self.cfg.policy.checkpoint)
        if trained:
            from ..config import video_role_map

            role_cameras = video_role_map(self.cfg)
            camera_sizes: dict[str, tuple[int, int]] = {}
            for role, cam_name in role_cameras.items():
                cam = self.cfg.cameras.get(cam_name)
                if cam is not None:
                    camera_sizes[role] = (int(cam.width), int(cam.height))
            prompt = getattr(policy, "prompt", None) or getattr(self.cfg.live, "prompt", "")
            trained_warnings = trained_input_warnings(
                trained,
                getattr(policy, "checkpoint", "") or self.cfg.policy.checkpoint,
                camera_sizes=camera_sizes,
                prompt=prompt,
            )
            for warning in trained_warnings:
                result.warnings.append(f"trained_inputs: {warning}")
        # Layered postprocess (model defaults > station.yaml > device calibration).
        try:
            actuator_names = [
                str(getattr(a, "name", f"actuator{i}"))
                for i, a in enumerate(self._actuation or controller.actuation)
            ]
            limits_arr = controller.limits
            limits = [[float(limits_arr[i, 0]), float(limits_arr[i, 1])] for i in range(len(limits_arr))]
            cp = (
                (selection.checkpoint if selection is not None else None)
                or getattr(policy, "checkpoint", None)
                or self.cfg.policy.checkpoint
            )
            model_defaults = getattr(policy, "model_postprocess", None)
            resolved = resolve_postprocess(
                self.cfg,
                actuators=actuator_names,
                limits=limits,
                checkpoint=cp,
                model_defaults=model_defaults,
                device_id=self._device_id(),
            )
            if resolved["errors"]:
                raise ConfigError("; ".join(resolved["errors"]))
            effective = resolved["effective"]
            window = effective.get("window") if isinstance(effective.get("window"), Mapping) else {}
            ready_w = window.get("ready") if window else None
            span_w = window.get("span") if window else None
            controller.postprocess_ready = (
                np.asarray(ready_w, dtype=np.float64) if ready_w is not None else None
            )
            controller.postprocess_span = (
                np.asarray(span_w, dtype=np.float64) if span_w is not None else None
            )
            controller.postprocess_max_speed = (
                float(effective["max_speed"]) if effective.get("max_speed") is not None else None
            )
            offset = effective.get("level_offset") or ()
            controller.postprocess_level_offset = np.asarray(offset, dtype=np.float64)
            self._policy_postprocess = resolved
            self._log(
                "info",
                f"policy postprocess effective={effective} sources={resolved['sources']}",
            )
            for warning in resolved["warnings"]:
                self._log("warn", f"postprocess: {warning}")
                result.warnings.append(f"postprocess: {warning}")
        except ConfigError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._log("warn", f"postprocess resolution failed: {exc}")
        for warning in result.warnings:
            self._log("warn", f"contract: {warning}")
            if warning.startswith("video_missing:"):
                self._log(
                    "warn",
                    f"video role {warning.split(':', 1)[1]!r} has no configured camera; "
                    "sending placeholder frame",
                )
        if not result.ok:
            raise PolicyCompatibilityError("; ".join(result.errors))
        self._contract_warnings = list(result.warnings)
        controller.set_policy(policy)
        self._log(
            "info",
            f"policy obs_window={self.cfg.policy.obs_window} obs_fps={self.cfg.policy.obs_fps} "
            f"async_prefetch={self.cfg.policy.async_prefetch} sync_above_ms={self.cfg.policy.sync_above_ms} "
            f"action_space={space}",
        )
        # Update heartbeat/registration capabilities with runtime details.
        link = self._link
        if link is not None:
            try:
                link.capabilities = self._runtime_capabilities()
            except Exception:  # noqa: BLE001
                pass

    def _attach_live_policy(
        self, policy: Any, selection: PolicySelection | None = None
    ) -> None:
        live = self.live
        if live is None:
            return
        try:
            if hasattr(live, "set_dream_client"):
                dream_client = getattr(policy, "dream_client", None)
                if dream_client is not None:
                    live.set_dream_client(dream_client)
            if selection is not None and hasattr(live, "set_running_model"):
                live.set_running_model(selection.checkpoint, selection.action_space)
        except Exception:  # noqa: BLE001 - Live View never affects control
            pass

    def _start_guard_message(self) -> str | None:
        link = self._link
        if link is not None and not link.connected:
            return "platform link is not connected; start refused"
        if link is None and not self.local and resolve_driver_plugin(self.cfg.driver) != "fake":
            return "platform lease required; start refused"
        return None

    def _cmd_start(self, controller: StationController, *, selection: Any = None) -> dict[str, Any]:
        try:
            parsed = self._parse_selection(selection)
        except ValueError as exc:
            message = str(exc)
            self._log("warn", f"start rejected: {message}")
            return {"ok": False, "action": "start", "state": self.state_value, "message": message}
        if parsed is not None:
            return self._cmd_start_selected(controller, parsed)
        if controller.state == StationState.RUNNING:
            self._log("info", "already running")
            return {"ok": True, "action": "start", "state": self.state_value, "message": "already running"}
        guard = self._start_guard_message()
        if guard is not None:
            self._log("warn", guard)
            return {"ok": False, "action": "start", "state": self.state_value, "message": guard}
        if self._policy is None:
            try:
                factory = self._policy_factory_override or (
                    lambda: create_policy(
                        self.cfg,
                        self.creds,
                        controller.ready,
                        registry=self._policy_registry,
                        actuation_spec=self._actuation,
                        action_width=controller.action_dim,
                        camera_manager=self._camera_manager,
                        driver=controller.driver,
                    )
                )
                self._policy = factory()
                selection = PolicySelection(
                    checkpoint=self._default_checkpoint(), action_space=None
                )
                try:
                    self._prepare_policy(controller, self._policy, selection)
                except Exception:
                    close_policy(self._policy)
                    self._policy = None
                    raise
                self._policy_selection = selection
                self._attach_live_policy(self._policy)
                self._log("info", "policy opened")
            except Exception as exc:  # noqa: BLE001
                self._log("error", f"policy open failed: {exc}")
                return {
                    "ok": False,
                    "action": "start",
                    "state": self.state_value,
                    "message": (
                        f"policy open failed: {exc}（机械臂驱动已连接/使能，未配置 VLA 策略模型；"
                        "可直接使用回零/急停/停止）"
                    ),
                }
        try:
            self._reset_episode(controller)
            controller.start()
            self._log("info", "started")
            return {"ok": True, "action": "start", "state": self.state_value, "message": "started"}
        except Exception as exc:  # noqa: BLE001
            self._log("error", f"start failed: {exc}")
            return {"ok": False, "action": "start", "state": self.state_value, "message": f"start failed: {exc}"}

    def _cmd_start_selected(
        self, controller: StationController, selection: PolicySelection
    ) -> dict[str, Any]:
        if controller.state == StationState.RUNNING:
            if self._selection_matches_current(selection) and self._policy is not None:
                self._log("info", "already running")
                return {"ok": True, "action": "start", "state": self.state_value, "message": "already running"}
        guard = self._start_guard_message()
        if guard is not None:
            self._log("warn", guard)
            return {"ok": False, "action": "start", "state": self.state_value, "message": guard}
        if (
            self._policy is not None
            and controller.state != StationState.RUNNING
            and self._selection_matches_current(selection)
        ):
            try:
                self._reset_episode(controller)
                controller.start()
                self._log("info", "started")
                return {"ok": True, "action": "start", "state": self.state_value, "message": "started"}
            except Exception as exc:  # noqa: BLE001
                self._log("error", f"start failed: {exc}")
                return {"ok": False, "action": "start", "state": self.state_value, "message": f"start failed: {exc}"}
        return self._switch_and_start(controller, selection)

    def _switch_and_start(
        self, controller: StationController, selection: PolicySelection
    ) -> dict[str, Any]:
        """Safe-stop -> release old session -> open new policy -> validate -> running."""
        space = selection.action_space or "joint"
        self._log(
            "info",
            f"switching policy checkpoint={selection.checkpoint!r} action_space={space!r}",
        )
        try:
            controller.prepare_switch(f"switch to {selection.checkpoint}")
        except Exception as exc:  # noqa: BLE001
            message = f"policy switch failed: {exc}"
            self._log("error", message)
            return {"ok": False, "action": "start", "state": self.state_value, "message": message}

        old_policy = self._policy
        self._policy = None
        self._policy_selection = None
        close_policy(old_policy)

        new_policy = None
        try:
            new_policy = self._open_selected_policy(controller, selection)
            self._prepare_policy(controller, new_policy, selection)
        except Exception as exc:  # noqa: BLE001 - model unavailable / schema / timeout
            close_policy(new_policy)
            controller.fail_switch(f"{type(exc).__name__}: {exc}")
            message = f"policy switch failed: {type(exc).__name__}: {exc}"
            self._log("error", message)
            return {"ok": False, "action": "start", "state": self.state_value, "message": message}

        try:
            controller.complete_switch(new_policy)
        except Exception as exc:  # noqa: BLE001 - e.g. estop during switch
            close_policy(new_policy)
            message = f"policy switch failed: {exc}"
            self._log("error", message)
            return {"ok": False, "action": "start", "state": self.state_value, "message": message}

        self._policy = new_policy
        self._policy_selection = selection
        self._attach_live_policy(new_policy, selection)
        self._reset_episode(controller)
        self._log(
            "info",
            f"switched checkpoint={selection.checkpoint!r} action_space={space!r} state=running",
        )
        return {"ok": True, "action": "start", "state": self.state_value, "message": "started"}

    # -- control loop --------------------------------------------------------------

    def _loop(self) -> None:
        period = 1.0 / self.cfg.station.control_hz
        next_t = time.monotonic()
        started_at = next_t
        next_log = started_at + self.log_interval_s
        while not self._stop_event.is_set():
            now = time.monotonic()
            res = None
            try:
                with self._cmd_lock:
                    drv = self._drv
                    controller = self._controller
                    link = self._link
                    ctrl_cfg = self._ctrl_cfg
                    if drv is not None and controller is not None and ctrl_cfg is not None:
                        if hasattr(drv, "read_actuation"):
                            _, q, dq = drv.read_actuation()
                        else:  # pragma: no cover
                            _, q, dq = drv.state()
                        fault = drv.fault_reason
                        if fault and controller.state == StationState.RUNNING:
                            controller.emergency_stop(f"driver fault: {fault}")
                            self._log("error", f"fault: {fault}")
                        res = controller.tick(q, dq, now=now)
                        drv.tick()
                        if link is not None:
                            status = "BUSY" if controller.state == StationState.RUNNING else (
                                "ERROR" if controller.state == StationState.ERROR else "ONLINE"
                            )
                            link.set_status(status)
                            link.tick_once(now)
                        with self._state_lock:
                            self._q = np.asarray(q, dtype=np.float64).copy()
                            self._dq = np.asarray(dq, dtype=np.float64).copy()
                            self._target = np.asarray(controller.target, dtype=np.float64).copy()
                        live = self.live
                        if live is not None:
                            live_error = controller.reason if controller.state == StationState.ERROR else None
                            try:
                                live.update_robot(
                                    status=controller.state.value,
                                    joints=self._q.tolist(),
                                    error=live_error,
                                )
                            except Exception:  # noqa: BLE001 - Live View never affects control
                                pass
                    else:
                        # No arm driver/controller yet: keep platform heartbeat + Live View alive.
                        if link is not None:
                            link.set_status("ONLINE")
                            link.tick_once(now)
                        live = self.live
                        if live is not None:
                            try:
                                live.update_robot(
                                    status="idle",
                                    joints=None,
                                    error=(
                                        self._arm_error
                                        or "机械臂未连接/未使能 (arm offline)"
                                    ),
                                )
                            except Exception:  # noqa: BLE001
                                pass
                    if link is not None:
                        arm_state = str(self._arm_status().get("state") or "")
                        if arm_state != self._last_caps_arm_state:
                            self._last_caps_arm_state = arm_state
                            self._update_link_capabilities()
            except Exception as exc:  # noqa: BLE001
                self._log("error", f"control loop error: {exc}")
                self._exit_code = 1
                self._stop_event.set()
                break

            link = self._link
            if link is not None and link.fatal_reason:
                self._log("error", f"fatal platform error: {link.fatal_reason}")
                self._exit_code = 2
                self._stop_event.set()
                break

            if now >= next_log:
                next_log = now + self.log_interval_s
                controller = self._controller
                rtt = link.rtt_summary() if link is not None else {"p50_ms": 0.0, "p95_ms": 0.0}
                pol = policy_summary(self._policy) if self._policy is not None else None
                state_name = controller.state.value if controller is not None else self.state_value
                msg = (
                    f"state={state_name} connected={link.connected if link else False} "
                    f"hb_rtt p50={rtt['p50_ms']:.2f}ms p95={rtt['p95_ms']:.2f}ms "
                    f"dropped={controller.dropped_frames if controller is not None else 0} "
                    f"heartbeats={link.heartbeats if link else 0}"
                )
                if controller is None and self._arm_error:
                    msg += f" arm=offline"
                if link is not None and link.lost_reason and not link.connected:
                    msg += f" lost={link.lost_reason}"
                if pol is not None:
                    msg += (
                        f" policy_req={pol['requests']} policy_rtt_p95={pol['rtt_p95_ms']:.2f}ms "
                        f"failures={pol['failures']}"
                    )
                if res is not None and res.reason:
                    msg += f" reason={res.reason}"
                self._log("info", msg)

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self._stop_event.wait(delay)
            elif delay < -period:
                next_t = time.monotonic()

    # -- snapshot ------------------------------------------------------------------

    def _current_prompt(self) -> str:
        policy = self._policy
        if policy is not None and hasattr(policy, "prompt"):
            try:
                return str(getattr(policy, "prompt") or "")
            except Exception:  # noqa: BLE001
                pass
        live = self.live
        if live is not None:
            task = getattr(live, "_task", None)
            if task is not None:
                return str(task)
        return ""

    @property
    def state_value(self) -> str:
        controller = self._controller
        if controller is not None:
            return controller.state.value
        return "error" if self._start_error else "idle"

    def snapshot(self) -> dict[str, Any]:
        controller = self._controller
        link = self._link
        drv = self._drv
        with self._state_lock:
            q = self._q.tolist()
            dq = self._dq.tolist()
            target = self._target.tolist()
        if controller is not None:
            limits = controller.limits
            low = limits[:, 0].tolist()
            high = limits[:, 1].tolist()
        else:
            _, arm = self.cfg.primary_arm()
            ready = np.asarray(arm.home, dtype=np.float64)
            low = (ready - 0.25).tolist()
            high = (ready + 0.25).tolist()
        span = (np.asarray(high, dtype=np.float64) - np.asarray(low, dtype=np.float64)) / 2.0

        if controller is not None:
            state = controller.state.value
            reason = controller.reason
            ticks = controller.total_ticks
            dropped = controller.dropped_frames
            policy_errors = controller.policy_errors
        else:
            state = self.state_value
            reason = self._arm_error or self._start_error
            ticks = dropped = policy_errors = 0

        if link is not None:
            rtt = link.rtt_summary()
            hb_rtt = {"p50": rtt.get("p50_ms", 0.0), "p95": rtt.get("p95_ms", 0.0), "max": rtt.get("max_ms", 0.0)}
            remaining = 0.0
            if link.connected and link.last_success_at is not None:
                elapsed = link.clock() - link.last_success_at
                remaining = max(0.0, float(self.cfg.station.lease_ttl_s) - elapsed)
            lease_expires = _utc_iso(time.time() + remaining) if link.connected else ""
            platform = {
                "device_id": self.cfg.robot.id,
                "serial": self.cfg.robot.serial,
                "name": self.cfg.robot.name,
                "model": self.cfg.robot.model,
                "online": bool(link.connected),
                "lease_session": link.session_id,
                "lease_expires_at": lease_expires,
                "lease_remaining_s": round(remaining, 2),
                "heartbeat_rtt_ms": hb_rtt,
                "last_error": link.fatal_reason or link.lost_reason or link.last_error or "",
                "local": False,
            }
        else:
            platform = {
                "device_id": self.cfg.robot.id,
                "serial": self.cfg.robot.serial,
                "name": self.cfg.robot.name,
                "model": self.cfg.robot.model,
                "online": False,
                "lease_session": "",
                "lease_expires_at": "",
                "lease_remaining_s": 0.0,
                "heartbeat_rtt_ms": {"p50": 0.0, "p95": 0.0, "max": 0.0},
                "last_error": self._platform_error,
                "local": bool(self.local or (resolve_driver_plugin(self.cfg.driver) == "fake" and not self.dry_run)),
            }

        pol_stats = policy_summary(self._policy) or {}
        active_selection = self._policy_selection
        policy = {
            "backend": self.cfg.policy.backend,
            "checkpoint": (
                active_selection.checkpoint
                if active_selection is not None and active_selection.checkpoint
                else self.cfg.policy.checkpoint
            ),
            "action_space": (
                active_selection.effective_action_space if active_selection is not None else "joint"
            ),
            "requests": int(pol_stats.get("requests", 0)),
            "retries": int(pol_stats.get("retries", 0)),
            "failures": int(pol_stats.get("failures", 0)),
            "rtt_p50_ms": float(pol_stats.get("rtt_p50_ms", 0.0)),
            "rtt_p95_ms": float(pol_stats.get("rtt_p95_ms", 0.0)),
            "rtt_max_ms": float(pol_stats.get("rtt_max_ms", 0.0)),
            "deadline_miss_pct": float(pol_stats.get("deadline_miss_pct", 0.0)),
            "mode": str(pol_stats.get("mode", "")),
            "prefetch_hits": int(pol_stats.get("prefetch_hits", 0)),
            "prefetch_misses": int(pol_stats.get("prefetch_misses", 0)),
            "buffer_rows": int(pol_stats.get("buffer_rows", 0)),
            "install_offset": int(pol_stats.get("install_offset", 0)),
            "prompt": self._current_prompt(),
            "task": self._current_prompt(),
        }
        return {
            "t": "state",
            "ts": time.time(),
            "station": {
                "state": state,
                "reason": reason,
                "dry_run": self.dry_run,
                "driver": {
                    "mode": self.cfg.driver.mode,
                    "plugin": resolve_driver_plugin(self.cfg.driver),
                    "name": getattr(drv, "name", self.cfg.driver.mode) if drv is not None else self.cfg.driver.mode,
                    "connected": bool(drv is not None and self._open_driver),
                    "fault": getattr(drv, "fault_reason", None) if drv is not None else None,
                    "read_only": bool(getattr(drv, "read_only", self.dry_run)) if drv is not None else self.dry_run,
                },
                "arm": self._arm_status(drv),
                "camera_status": self._camera_status(),
                "q": q,
                "dq": dq,
                "target": target,
                "limits": {"span": span.tolist(), "low": low, "high": high},
                "ticks": ticks,
                "dropped_frames": dropped,
                "policy_errors": policy_errors,
                "contract_warnings": list(self._contract_warnings),
                "policy_postprocess": self._postprocess_summary(),
            },
            "platform": platform,
            "policy": policy,
            "cameras": list(self.cfg.cameras.keys()),
            "live": self.live_stats(),
        }

    # -- cameras -------------------------------------------------------------------

    def camera_names(self) -> list[str]:
        return list(self.cfg.cameras.keys())

    @contextmanager
    def camera_stream(self, name: str):
        """Open a camera on first subscriber and close it when the last one leaves."""
        if name not in self.cfg.cameras:
            raise KeyError(name)
        manager = self._camera_manager
        if manager is None:
            manager = CameraManager(self.cfg, driver=self._drv, background=False)
            self._camera_manager = manager
        with manager.camera_stream(name) as cam:
            yield cam

    def camera_frame_jpeg(self, name: str, *, max_age_s: float | None = None) -> bytes | None:
        """Latest JPEG for ``name`` from the shared camera manager (no direct device read)."""
        if name not in self.cfg.cameras:
            raise KeyError(name)
        manager = self._camera_manager
        if manager is None:
            manager = CameraManager(self.cfg, driver=self._drv, background=False)
            self._camera_manager = manager
        jpeg, _reason = manager.get_frame(name, max_age_s=max_age_s)
        return jpeg

    # -- platform / config operations for the GUI ----------------------------------

    def _platform_client(self) -> PlatformClient:
        if self.client is not None:
            return self.client
        if not self.creds.api_key:
            raise ValueError("API key is missing; log in first")
        return PlatformClient(self.creds.resolved_api_url(self.cfg), self.creds.api_key)

    def auth_status(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "configured": bool(self.creds.api_key),
            "api_url": self.creds.resolved_api_url(self.cfg),
            "gateway_url": self.creds.resolved_gateway_url(self.cfg),
            "data_url": self.creds.resolved_data_url(self.cfg),
            "api_key": mask_secret(self.creds.api_key),
            "credentials_path": str(self.creds_path) if self.creds_path else "",
        }
        if self.creds.api_key:
            try:
                me = self._platform_client().me()
                out["tenant"] = me.get("tenant", {})
                out["key"] = me.get("key", {})
            except (PlatformApiError, PlatformUnavailable, ValueError) as exc:
                out["error"] = str(exc)
        return out

    def auth_login(
        self,
        *,
        api_key: str,
        api_url: str = "",
        gateway_url: str = "",
        data_url: str = "",
    ) -> dict[str, Any]:
        key = (api_key or "").strip()
        if not key:
            raise ValueError("api_key is required")
        new_creds = Credentials(
            api_key=key,
            api_url=(api_url or self.creds.api_url).strip(),
            gateway_url=(gateway_url or self.creds.gateway_url).strip(),
            data_url=(data_url or self.creds.data_url).strip(),
            assistant_api_key=self.creds.assistant_api_key,
        )
        client = PlatformClient(new_creds.resolved_api_url(self.cfg), new_creds.api_key)
        me = client.me()
        if self.creds_path is not None:
            save_credentials(new_creds, self.creds_path)
        self.creds = new_creds
        self.client = None
        self.log.add_secret(key)
        apply_credentials_to_env(new_creds, self.cfg)
        self._log("info", "credentials updated", api_url=new_creds.resolved_api_url(self.cfg))
        if self._started and not self.local:
            self._attach_or_refresh_link(client)
        return {
            "tenant": me.get("tenant", {}),
            "key": me.get("key", {}),
            "api_url": new_creds.resolved_api_url(self.cfg),
            "api_key": mask_secret(key),
        }

    def _attach_or_refresh_link(self, client: PlatformClient) -> None:
        if not self.cfg.robot.id:
            self._platform_error = "device is not registered; finish setup on the devices page"
            return
        if self._link is not None:
            self._link.client = client
            return
        controller = self._controller
        if controller is None:
            return
        link = PlatformLink(
            client,
            self.cfg.robot.id,
            self._session_id,
            LinkConfig(
                heartbeat_interval_s=self.cfg.station.heartbeat_interval_s,
                lease_ttl_s=self.cfg.station.lease_ttl_s,
                heartbeat_timeout_s=self.cfg.station.heartbeat_timeout_s,
            ),
            status="ONLINE",
            firmware_version=self.cfg.robot.firmware_version,
            sdk_version=self.cfg.robot.sdk_version,
            capabilities=self._runtime_capabilities(),
            on_disconnect=lambda reason: controller.emergency_stop(f"platform disconnect: {reason}"),
        )
        try:
            link.acquire()
        except (PlatformApiError, PlatformUnavailable) as exc:
            self._platform_error = str(exc)
            return
        with self._cmd_lock:
            self._link = link
            self._platform_error = ""

    def list_devices(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return self._platform_client().all_devices(limit=limit)

    def discovery(self) -> dict[str, list[str]]:
        return {"serial_ports": discover_serial_ports(), "cameras": discover_cameras()}

    def dry_run_test(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        from ..station.runner import run_dry_run

        cfg = self._build_setup_candidate(payload)
        duration = float(payload.get("dry_run_s") or 0.5)
        lines: list[str] = []
        try:
            result = run_dry_run(
                cfg,
                duration_s=duration,
                driver=create_driver(cfg, read_only=True),
                stdout=lines.append,
            )
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc), "output": lines}
        return {"ok": True, "result": result, "output": lines}

    def _build_setup_candidate(self, payload: Mapping[str, Any]) -> StationConfig:
        from ..setup import build_setup_config

        specs = _camera_specs(payload.get("cameras"))
        camera_map = None
        if specs:
            from ..setup import parse_camera_specs

            camera_map = parse_camera_specs(specs)
        return build_setup_config(
            self.cfg,
            serial=payload.get("serial") or None,
            name=payload.get("name") or None,
            model=payload.get("model") or None,
            port=payload.get("port") or None,
            embodiment=payload.get("embodiment") or None,
            checkpoint=payload.get("checkpoint") or None,
            driver_mode=payload.get("driver_mode") or None,
            cameras=camera_map,
        )

    def current_device_status(self) -> dict[str, Any]:
        """Compare the configured device binding with the platform record."""
        configured = {
            "id": self.cfg.robot.id,
            "serial": self.cfg.robot.serial,
            "name": self.cfg.robot.name,
            "model": self.cfg.robot.model,
        }
        result: dict[str, Any] = {
            "configured": configured,
            "platform": None,
            "checked": False,
            "consistent": True,
            "warnings": [],
        }
        warnings: list[str] = []
        if not configured["id"]:
            warnings.append("no device is bound in station.yaml")
            result["warnings"] = warnings
            result["consistent"] = False
            return result
        if not self.creds.api_key:
            result["checked"] = False
            return result
        try:
            record = self._platform_client().get_device(configured["id"])
        except PlatformApiError as exc:
            if exc.status_code == 404:
                warnings.append(
                    f"bound device {configured['id']} was not found on the platform (404)"
                )
            else:
                warnings.append(f"platform device check failed: {exc.status_code} {exc.code}: {exc.message}")
            result["warnings"] = warnings
            result["consistent"] = False
            return result
        except (PlatformUnavailable, ValueError) as exc:
            result["check_error"] = str(exc)
            return result
        result["checked"] = True
        result["platform"] = record if isinstance(record, dict) else None
        if isinstance(record, dict):
            platform_serial = str(record.get("serial") or "")
            if platform_serial and platform_serial != configured["serial"]:
                warnings.append(
                    f"serial mismatch: station.yaml={configured['serial']!r} platform={platform_serial!r}"
                )
            platform_name = str(record.get("name") or "")
            if configured["name"] and platform_name and platform_name != configured["name"]:
                warnings.append(
                    f"name mismatch: station.yaml={configured['name']!r} platform={platform_name!r}"
                )
        result["warnings"] = warnings
        result["consistent"] = len(warnings) == 0
        return result

    def bind_device(self, device_id: str) -> dict[str, Any]:
        """Select an existing platform device for station.yaml and restart the service.

        This only switches the locally controlled device; it never registers or
        binds anything on the platform.
        """
        device_id = str(device_id or "").strip()
        if not device_id:
            raise ValueError("device_id is required")
        client = self._platform_client()
        device = client.get_device(device_id)
        if not isinstance(device, dict) or not device.get("id"):
            raise ValueError(f"platform returned no device for {device_id!r}")
        self.cfg.robot.id = str(device["id"])
        self.cfg.robot.serial = str(device.get("serial") or self.cfg.robot.serial or "")
        self.cfg.robot.name = str(device.get("name") or self.cfg.robot.name or "")
        if device.get("model"):
            self.cfg.robot.model = str(device["model"])
        if device.get("firmware_version"):
            self.cfg.robot.firmware_version = str(device["firmware_version"])
        if device.get("sdk_version"):
            self.cfg.robot.sdk_version = str(device["sdk_version"])
        validate_station_config(self.cfg)
        if self.cfg_path is not None:
            save_station_config(self.cfg, self.cfg_path)
        self._log(
            "info",
            f"selected current device id={self.cfg.robot.id} serial={self.cfg.robot.serial} name={self.cfg.robot.name}",
        )
        restarted = False
        message = ""
        try:
            if self._started:
                self.restart()
            else:
                self.start()
            restarted = True
        except Exception as exc:  # noqa: BLE001 - keep the server up and report the error
            self._start_error = str(exc)
            message = str(exc)
            self._log("warn", f"service start after bind failed: {exc}")
        return {
            "ok": restarted,
            "device": device,
            "config": config_to_dict(self.cfg),
            "restarted": restarted,
            "state": self.state_value,
            "message": message,
        }

    def register_setup(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        from ..setup import run_setup

        lines: list[str] = []

        def sink(line: str) -> None:
            lines.append(line)
            self._log("info", line, category="setup")

        previous_device_id = self.cfg.robot.id
        result = run_setup(
            existing=self.cfg,
            creds=self.creds,
            creds_path=self.creds_path,
            station_path=self.cfg_path,
            serial=payload.get("serial") or None,
            name=payload.get("name") or None,
            model=payload.get("model") or None,
            port=payload.get("port") or None,
            embodiment=payload.get("embodiment") or None,
            checkpoint=payload.get("checkpoint") or None,
            driver_mode=payload.get("driver_mode") or None,
            camera_specs=_camera_specs(payload.get("cameras")),
            dry_run=bool(payload.get("dry_run", False)),
            dry_run_s=float(payload.get("dry_run_s") or 0.5),
            save=bool(payload.get("save", True)),
            register=bool(payload.get("register_device", payload.get("register", True))),
            stdout=sink,
        )
        bound_device = result.get("device")
        if isinstance(bound_device, Mapping) and bound_device.get("id"):
            same_device = bool(previous_device_id) and str(bound_device.get("id")) == previous_device_id
            self._log(
                "info",
                f"device {'updated' if same_device else 'bound'} id={bound_device.get('id')} "
                f"serial={bound_device.get('serial')} "
                f"registered_at={bound_device.get('registered_at') or '-'}",
                category="setup",
            )
        if result.get("credentials") is not None:
            self.creds = result["credentials"]
        apply_credentials_to_env(self.creds, self.cfg)
        old_runtime = self._runtime_signature(self.cfg)
        new_cfg = result["config"]
        self.cfg = new_cfg
        changed = self._runtime_signature(new_cfg) != old_runtime
        if changed or not self._started:
            try:
                if self._started:
                    self.restart()
                else:
                    self.start()
            except Exception as exc:  # noqa: BLE001
                self._start_error = str(exc)
                self._log("warn", f"service start after setup failed: {exc}", category="setup")
        return {
            "device": result["device"],
            "dry_run": result["dry_run"],
            "config": config_to_dict(new_cfg),
            "output": lines,
            "restarted": changed or not self._started,
        }

    @staticmethod
    def _runtime_signature(cfg: StationConfig) -> str:
        import json

        data = config_to_dict(cfg)
        return json.dumps(
            {
                "driver": data["driver"],
                "arms": data["arms"],
                "station": data["station"],
                "policy": data["policy"],
                "robot": data["robot"],
                "cameras": data["cameras"],
                "live": data["live"],
                "perception": data.get("perception"),
            },
            sort_keys=True,
            default=str,
        )

    def config_get(self) -> dict[str, Any]:
        return {
            "config": config_to_dict(self.cfg),
            "credentials": {
                "configured": bool(self.creds.api_key),
                "api_key": mask_secret(self.creds.api_key),
                "api_url": self.creds.resolved_api_url(self.cfg),
                "gateway_url": self.creds.resolved_gateway_url(self.cfg),
                "data_url": self.creds.resolved_data_url(self.cfg),
            },
            "paths": {
                "config": str(self.cfg_path) if self.cfg_path else "",
                "credentials": str(self.creds_path) if self.creds_path else "",
                "logs": str(self.log.path),
            },
        }

    def config_update(self, data: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(data, Mapping):
            raise ConfigError("config payload must be an object")
        current = config_to_dict(self.cfg)
        merged = _deep_merge(current, data)
        new_cfg = config_from_dict(merged)
        validate_station_config(new_cfg)
        changed = self._runtime_signature(new_cfg) != self._runtime_signature(self.cfg)
        if self.cfg_path is not None:
            save_station_config(new_cfg, self.cfg_path)
        self.cfg = new_cfg
        self._log("info", "station config saved")
        return {"saved": True, "restart_required": bool(changed and self._started), "config": config_to_dict(new_cfg)}

    def export(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        fmt = str(payload.get("format") or "jsonl").lower()
        if fmt not in ("jsonl", "csv"):
            raise ValueError("format must be 'jsonl' or 'csv'")
        source = str(payload.get("source") or ("logs" if payload.get("content") is None else "content"))
        if source == "logs":
            entries = self.log.query(
                limit=int(payload.get("limit") or 10000),
                level=payload.get("level") or None,
                category=payload.get("category") or None,
                q=payload.get("q") or None,
            )
            content = format_logs(entries, fmt)
        elif source == "state":
            import json

            content = json.dumps(self.snapshot(), ensure_ascii=False, indent=2)
        else:
            content = str(payload.get("content") or "")
        ext = "json" if source == "state" else fmt
        stamp = time.strftime("%Y%m%d-%H%M%S")
        suggested = str(payload.get("name") or f"litearm-{source}-{stamp}.{ext}")
        if "." not in Path(suggested).name:
            suggested = f"{suggested}.{ext}"
        target: str | None = None
        if self.save_dialog is not None:
            try:
                target = self.save_dialog(suggested)
            except Exception:  # noqa: BLE001
                target = None
        if not target:
            export_dir = self.log.log_dir.parent / "exports"
            export_dir.mkdir(parents=True, exist_ok=True)
            target = str(export_dir / Path(suggested).name)
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        self._log("info", f"exported {source} to {path}")
        return {"path": str(path), "bytes": len(content.encode("utf-8"))}
