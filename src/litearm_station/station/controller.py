"""Station state machine: IDLE -> RUNNING -> safe stop, plus model switching.

The controller operates on an **actuator target vector** in ``actuation_spec``
order (joints + optional grippers).  It runs one fixed pipeline per tick:

1. current actuator state (``pos``/``vel`` in actuator-spec order);
2. state part resolution (core body parts + driver local state parts);
3. policy call over the contract session -> actuator target row/chunk;
4. generic safety (hard actuator limits, rate limit, optional EMA, chunk
   starvation policy);
5. ``driver.write_actuation(target)``.

No task or model semantics live here; model-side action post-processing is done
by the model service.
"""

from __future__ import annotations

import enum
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..policy_client import PolicyFatal, PolicyUnavailable
from .chunks import ChunkConfig, ChunkPlayer
from .safety import SafetyError, clamp_target, slew_limit
from .state import StateResolver, StateUnavailable
from .tasks import EmbodimentTask, Task, make_task, map_action_row, normalize_action_schema, parse_state_spans


class StationState(str, enum.Enum):
    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"
    SWITCHING = "switching"
    SAFE_STOP = "safe_stop"
    ERROR = "error"


@dataclass
class ControlConfig:
    control_hz: float = 50.0
    max_speed: float = 1.0
    # Generic optional low-pass filter (1.0 = no smoothing).
    ema_alpha: float = 1.0
    watchdog_timeout_s: float = 0.5
    safe_stop: str = "home"
    max_policy_starve: int = 5
    home_speed: float = 0.35
    # Model action chunk timing: chunks are decoded at policy_action_hz; when a chunk ends
    # the starvation policy holds, decelerates and finally stops.
    policy_action_hz: float = 20.0
    chunk_hold_s: float = 0.2
    chunk_decelerate_s: float = 0.5
    chunk_timeout_s: float = 1.0
    chunk_refresh_fraction: float = 0.25
    # Phase 2 robot-side postprocess (replaces model-online ema_window):
    # window -> EMA -> slew -> level_offset -> hard limits.
    postprocess_ready: tuple[float, ...] | None = None
    postprocess_span: tuple[float, ...] | None = None
    postprocess_max_speed: float | None = None
    postprocess_level_offset: tuple[float, ...] = ()


@dataclass
class StepResult:
    state: str
    target: np.ndarray | None = None
    raw_action: np.ndarray | None = None
    active: bool = False
    reason: str = ""
    policy_error: str = ""
    chunk_phase: str = ""
    result_unknown: bool = False


class StationController:
    """Deterministic control step used by ``robot run`` and ``robot up``."""

    def __init__(
        self,
        driver,
        ready: np.ndarray,
        cfg: ControlConfig,
        *,
        policy: Callable[[np.ndarray], np.ndarray] | None = None,
        clock: Callable[[], float] = time.monotonic,
        dry_run: bool = False,
        task: Task | None = None,
        state_resolver: StateResolver | None = None,
        actuation_spec=None,
        action_schema: dict | None = None,
        action_space: str = "joint",
        eef_mapper: Callable | None = None,
        action_dim: int | None = None,
    ) -> None:
        if actuation_spec is None:
            if not hasattr(driver, "actuation_spec"):
                raise SafetyError("driver does not expose actuation_spec()")
            actuation_spec = driver.actuation_spec()
        self.actuation = tuple(actuation_spec)
        if not self.actuation:
            raise SafetyError("actuation_spec must contain at least one actuator")
        self.actuator_count = len(self.actuation)
        self.joint_count = sum(1 for spec in self.actuation if getattr(spec, "kind", "joint") == "joint")
        ready_arr = np.asarray(ready, dtype=np.float64).reshape(-1)
        if ready_arr.shape != (self.actuator_count,):
            raise SafetyError(
                f"ready pose has {ready_arr.size} values, actuation_spec expects "
                f"{self.actuator_count}"
            )
        if not np.isfinite(ready_arr).all():
            raise SafetyError("ready pose must be finite")
        self.driver = driver
        self.ready = ready_arr.copy()
        self.cfg = cfg
        self.policy = policy
        self.clock = clock
        self.dry_run = bool(dry_run)
        self.dt = 1.0 / float(cfg.control_hz)
        self.action_dim = int(action_dim) if action_dim is not None else self.actuator_count
        if self.action_dim != self.actuator_count:
            raise SafetyError(
                f"contract action width {self.action_dim} does not match actuator count "
                f"{self.actuator_count}"
            )
        self.raw_action_dim = self.action_dim
        self.limits = np.column_stack(
            ([float(a.lower) for a in self.actuation], [float(a.upper) for a in self.actuation])
        )
        self.max_velocities = np.asarray(
            [float(a.max_velocity) for a in self.actuation], dtype=np.float64
        )
        self.task = task or make_task(
            None,
            joint_count=self.joint_count,
            action_width=self.action_dim,
        )
        if self.task.action_dim != self.action_dim:
            raise SafetyError(
                f"task action_dim {self.task.action_dim} != expected {self.action_dim}"
            )
        self.action_schema = normalize_action_schema(action_schema)
        self.action_space = action_space or "joint"
        self.eef_mapper = eef_mapper
        self.state_resolver = state_resolver or StateResolver(
            driver, actuation=self.actuation, clock=clock
        )
        self.ema_alpha = float(cfg.ema_alpha)
        if not 0 < self.ema_alpha <= 1.0:
            raise SafetyError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")
        ready_raw = getattr(cfg, "postprocess_ready", None)
        span_raw = getattr(cfg, "postprocess_span", None)
        if (ready_raw is None) != (span_raw is None):
            raise SafetyError("postprocess window needs both ready and span")
        self.postprocess_ready = None if ready_raw is None else np.asarray(ready_raw, dtype=np.float64)
        self.postprocess_span = None if span_raw is None else np.asarray(span_raw, dtype=np.float64)
        if self.postprocess_ready is not None:
            if self.postprocess_ready.shape != (self.action_dim,) or self.postprocess_span.shape != (self.action_dim,):
                raise SafetyError(
                    f"postprocess window width must match action_dim {self.action_dim}"
                )
            if np.any(self.postprocess_span <= 0):
                raise SafetyError("postprocess span values must be positive")
        self.postprocess_max_speed = (
            float(cfg.postprocess_max_speed)
            if getattr(cfg, "postprocess_max_speed", None) is not None
            else None
        )
        if self.postprocess_max_speed is not None and not 0 < self.postprocess_max_speed <= 5.0:
            raise SafetyError(
                f"postprocess max_speed must be in (0, 5], got {self.postprocess_max_speed}"
            )
        offset_raw = getattr(cfg, "postprocess_level_offset", ()) or ()
        self.postprocess_level_offset = np.asarray(offset_raw, dtype=np.float64)
        if self.postprocess_level_offset.size not in (0, self.action_dim):
            raise SafetyError(
                f"postprocess level_offset width must match action_dim {self.action_dim}"
            )
        self._filtered_target = self.ready.copy()
        self._slew_state = self.ready.copy()
        # Target held while IDLE: starts at ready/home and follows move_joint targets.
        self.hold_target = self.ready.copy()
        self.chunk_player = ChunkPlayer(
            ChunkConfig(
                hold_s=float(getattr(cfg, "chunk_hold_s", 0.2)),
                decelerate_s=float(getattr(cfg, "chunk_decelerate_s", 0.5)),
                timeout_s=float(getattr(cfg, "chunk_timeout_s", 1.0)),
                refresh_fraction=float(getattr(cfg, "chunk_refresh_fraction", 0.25)),
            ),
            action_dim=self.action_dim,
        )
        self.policy_action_hz = float(getattr(cfg, "policy_action_hz", 20.0))
        self.state = StationState.IDLE
        self.reason = ""
        self.target = self.ready.copy()
        self.last_contract_action = np.zeros(self.action_dim, dtype=np.float64)
        self.last_action_feedback = self.ready.copy()
        self.last_tick: float | None = None
        self.last_command: float | None = None
        self.policy_starve = 0
        self.policy_errors = 0
        self.observation_unavailable = 0
        self.dropped_frames = 0
        self.total_ticks = 0
        self._estop_generation = 0
        self._switch_generation = 0
        self.switches = 0
        self.switch_failures = 0

    # -- lifecycle -----------------------------------------------------------------

    def _reset_runtime(self) -> None:
        self.chunk_player.reset()
        self._filtered_target = self.ready.copy()
        self._slew_state = self.ready.copy()
        self.target = self.ready.copy()
        self.hold_target = self.ready.copy()
        self.last_contract_action[:] = 0.0
        self.last_action_feedback = self.ready.copy()

    def _adopt_policy_task(self, policy: Any) -> None:
        """Uses the model's ``embodiment_config`` state parts for observation assembly."""
        space = getattr(policy, "action_space", None)
        if isinstance(space, str) and space:
            self.action_space = space
        raw_width = getattr(policy, "action_width", None)
        if isinstance(raw_width, int) and raw_width > 0:
            self.raw_action_dim = int(raw_width)
        mapper = getattr(policy, "eef_mapper", None)
        if mapper is not None:
            self.eef_mapper = mapper
        config = getattr(policy, "embodiment_config", None)
        if not isinstance(config, dict):
            return
        spans = parse_state_spans(config)
        if not spans:
            return
        self.task = EmbodimentTask(self.action_dim, spans)

    def set_policy(self, policy: Callable[[np.ndarray], np.ndarray]) -> None:
        self.policy = policy
        self._adopt_policy_task(policy)

    def set_state_resolver(self, resolver: StateResolver) -> None:
        self.state_resolver = resolver

    def start(self) -> None:
        if self.dry_run:
            raise SafetyError("dry-run controller cannot start motion")
        if self.state == StationState.SWITCHING:
            raise SafetyError("model switch is in progress")
        if self.policy is None:
            raise SafetyError("no policy configured")
        self._reset_runtime()
        self.reason = ""
        self.policy_starve = 0
        now = self.clock()
        self.last_tick = now
        self.last_command = now
        self.state = StationState.RUNNING

    def stop(self, reason: str = "stop") -> None:
        if self.state == StationState.RUNNING:
            self.state = StationState.STOPPING
        self.reason = reason
        self._enter_safe_state()

    def emergency_stop(self, reason: str) -> None:
        # Local/remote estop always wins over a model switch in progress.
        self._estop_generation += 1
        invalidate = getattr(self.policy, "invalidate", None)
        if callable(invalidate):
            try:
                invalidate()
            except Exception:  # noqa: BLE001 - estop must never fail on a policy hook
                pass
        self.reason = reason
        self.state = StationState.STOPPING
        self._enter_safe_state()

    def _apply_safe_stop(self) -> None:
        mode = self.cfg.safe_stop
        if self.dry_run:
            return
        if mode == "home":
            vel = min(self.cfg.home_speed, self.cfg.max_speed)
            ramp = getattr(self.driver, "ramp_to_actuation", None)
            if callable(ramp):
                ramp(self.ready, max_vel=vel)
            else:
                self.driver.ramp_to(self.ready[: self.joint_count], max_vel=vel)
            self.target = self.ready.copy()
            self._slew_state = self.ready.copy()
            self.hold_target = self.ready.copy()
        elif mode == "hold":
            _, pos, _ = self.driver.read_actuation()
            self.driver.write_actuation(np.asarray(pos, dtype=np.float64), now=self.clock())
            self.target = np.asarray(pos, dtype=np.float64).copy()
            self._slew_state = self.target.copy()
            self.hold_target = self.target.copy()
        elif mode == "off":
            self.driver.torque_off()
        else:
            raise SafetyError(f"unknown safe_stop mode: {mode!r}")

    def _enter_safe_state(self) -> None:
        self.last_tick = None
        try:
            self._apply_safe_stop()
            self.state = StationState.SAFE_STOP
        except Exception as exc:  # noqa: BLE001 - always report the failure state
            self.reason = f"{self.reason} (safe_stop failed: {exc})"
            self.state = StationState.ERROR

    # -- model switching -----------------------------------------------------------

    def prepare_switch(self, reason: str = "model switch") -> None:
        if self.dry_run:
            raise SafetyError("dry-run controller cannot switch policy")
        self.last_tick = None
        self.reason = reason
        self.state = StationState.STOPPING
        try:
            self._apply_safe_stop()
        except Exception as exc:  # noqa: BLE001
            self.reason = f"{reason} (safe_stop failed: {exc})"
            self.state = StationState.ERROR
            self.switch_failures += 1
            raise SafetyError(self.reason) from exc
        self.policy = None
        self._switch_generation = self._estop_generation
        self.state = StationState.SWITCHING

    def complete_switch(self, policy: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        if self.state != StationState.SWITCHING:
            raise SafetyError(f"cannot complete switch from state {self.state.value}")
        if self._estop_generation != self._switch_generation:
            self._fail_switch_state("emergency stop during model switch")
            raise SafetyError(self.reason)
        if policy is not None:
            self.policy = policy
            self._adopt_policy_task(policy)
        if self.policy is None or not callable(self.policy):
            self._fail_switch_state("no policy configured")
            raise SafetyError(self.reason)
        self._reset_runtime()
        self.reason = ""
        self.policy_starve = 0
        now = self.clock()
        self.last_tick = now
        self.last_command = now
        self.switches += 1
        self.state = StationState.RUNNING

    def fail_switch(self, reason: str) -> None:
        self._fail_switch_state(reason)

    def _fail_switch_state(self, reason: str) -> None:
        self.policy = None
        self.last_tick = None
        self.reason = f"switch failed: {reason}"
        self.switch_failures += 1
        try:
            self._apply_safe_stop()
            self.state = StationState.SAFE_STOP
        except Exception as exc:  # noqa: BLE001
            self.reason = f"{self.reason} (safe_stop failed: {exc})"
            self.state = StationState.ERROR

    def home(self) -> None:
        if self.dry_run:
            return
        vel = min(self.cfg.home_speed, self.cfg.max_speed)
        ramp = getattr(self.driver, "ramp_to_actuation", None)
        if callable(ramp):
            ramp(self.ready, max_vel=vel)
        else:
            self.driver.ramp_to(self.ready[: self.joint_count], max_vel=vel)
        self.target = self.ready.copy()
        self._slew_state = self.ready.copy()
        self.hold_target = self.ready.copy()
        self._filtered_target = self.ready.copy()
        self.last_action_feedback = self.ready.copy()
        self.chunk_player.reset()
        self.last_contract_action[:] = 0.0
        self.state = StationState.IDLE
        self.reason = "home"

    def reset(self) -> None:
        self._filtered_target = self.ready.copy()
        self._slew_state = self.ready.copy()
        self.target = self.ready.copy()
        self.hold_target = self.ready.copy()
        self.last_action_feedback = self.ready.copy()
        self.chunk_player.reset()
        self.last_contract_action[:] = 0.0
        self.state = StationState.IDLE
        self.reason = "reset"

    def joint_layout(self) -> tuple[list[int], list[str]]:
        """Actuator indices and names of the joint actuators (actuation-spec order)."""
        indices = [
            i for i, spec in enumerate(self.actuation) if getattr(spec, "kind", "joint") == "joint"
        ]
        names = [
            str(getattr(self.actuation[i], "name", f"joint{i}")) for i in indices
        ]
        return indices, names

    @staticmethod
    def _motion_result(
        ok: bool,
        action: str,
        reason: str,
        message: str,
        *,
        state: str,
        target_values: Sequence[float] | None = None,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": bool(ok),
            "action": action,
            "state": state,
            "reason": reason,
            "message": message,
        }
        if target_values is not None:
            out["target"] = [float(v) for v in target_values]
        if duration_s is not None:
            out["duration_s"] = round(float(duration_s), 6)
        return out

    def move_joint(
        self,
        joints: Sequence[float] | Mapping[str, float],
        *,
        speed: float | None = None,
        reason: str = "move_joint",
        pose_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Move the arm to absolute joint targets in joint space.

        ``joints`` is either a full sequence in actuation-spec joint order or a
        mapping of joint name -> angle (rad); unspecified joints keep their
        current ``hold_target`` value.  Non-joint actuators (e.g. grippers) keep
        their current ``hold_target`` target.  The motion is executed by
        ``driver.ramp_to_actuation``; on completion the controller stays IDLE
        and holds the new target.
        """
        action = str(reason or "move_joint")

        def fail(code: str, message: str) -> dict[str, Any]:
            return self._motion_result(False, action, code, message, state=self.state.value)

        if self.dry_run:
            return fail("dry_run", "dry-run: motion commands are disabled")
        if self.state == StationState.ERROR:
            return fail(
                "state_not_ready",
                f"controller is in ERROR state ({self.reason}); reset first",
            )
        if self.state not in (StationState.IDLE, StationState.SAFE_STOP):
            return fail(
                "state_not_ready",
                f"controller is {self.state.value}; stop before point-to-point motion",
            )

        indices, names = self.joint_layout()
        if not indices:
            return fail("invalid_target", "driver exposes no joint actuators")

        target = self.hold_target.copy()
        if isinstance(joints, Mapping):
            unknown = sorted(str(k) for k in joints if k not in names)
            if unknown:
                return fail(
                    "invalid_target",
                    f"unknown joint name(s) {unknown}; known joints: {names}",
                )
            requested: dict[str, Any] = {str(k): v for k, v in joints.items()}
        elif isinstance(joints, (str, bytes)):
            return fail(
                "invalid_target",
                "joints must be a list of angles (rad) or a mapping of joint name -> angle",
            )
        else:
            try:
                seq = list(joints)
            except TypeError:
                return fail(
                    "invalid_target",
                    "joints must be a list of angles (rad) or a mapping of joint name -> angle",
                )
            if len(seq) != len(indices):
                return fail(
                    "invalid_target",
                    f"expected {len(indices)} joint values for {names}, got {len(seq)}",
                )
            requested = {name: value for name, value in zip(names, seq)}

        for name, raw in requested.items():
            if isinstance(raw, bool):
                return fail("invalid_target", f"joint {name} value must be a number")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                return fail("invalid_target", f"joint {name} value is not a number: {raw!r}")
            if not np.isfinite(value):
                return fail("invalid_target", f"joint {name} value is not finite: {raw!r}")
            idx = indices[names.index(name)]
            lo = float(self.limits[idx, 0])
            hi = float(self.limits[idx, 1])
            if value < lo or value > hi:
                return fail(
                    "out_of_limits",
                    f"{name}={value:.6f} rad is outside limits [{lo:.6f}, {hi:.6f}] rad",
                )
            target[idx] = value

        speed_cap = min(float(self.cfg.max_speed), float(np.min(self.max_velocities[indices])))
        if speed is None:
            use_speed = min(float(self.cfg.home_speed), float(self.cfg.max_speed))
        else:
            if isinstance(speed, bool):
                return fail("invalid_speed", f"speed must be a positive number (rad/s), got {speed!r}")
            try:
                use_speed = float(speed)
            except (TypeError, ValueError):
                return fail("invalid_speed", f"speed must be a positive number (rad/s), got {speed!r}")
            if not np.isfinite(use_speed) or use_speed <= 0:
                return fail("invalid_speed", f"speed must be > 0 rad/s, got {speed!r}")
            if use_speed > speed_cap + 1e-9:
                return fail(
                    "invalid_speed",
                    f"speed {use_speed:.3f} rad/s exceeds limit {speed_cap:.3f} rad/s",
                )
        if not np.isfinite(use_speed) or use_speed <= 0:
            use_speed = speed_cap
        use_speed = min(use_speed, speed_cap)

        estop_gen = self._estop_generation
        prev_state = self.state
        prev_reason = self.reason
        started = time.monotonic()
        ramp = getattr(self.driver, "ramp_to_actuation", None)
        try:
            if callable(ramp):
                ramp(target, max_vel=use_speed)
            else:  # pragma: no cover - legacy joint-only driver
                self.driver.ramp_to(target[: self.joint_count], max_vel=use_speed)
        except Exception as exc:  # noqa: BLE001 - surface driver failure as structured result
            return fail("driver_fault", f"driver ramp failed: {exc}")

        interrupted = (
            self._estop_generation != estop_gen
            or self.state != prev_state
            or (prev_state == StationState.SAFE_STOP and self.reason != prev_reason)
        )
        if interrupted:
            return fail(
                "estop_interrupted",
                "motion interrupted by safety stop: "
                f"state={self.state.value} reason={self.reason}",
            )

        self.target = target.copy()
        self._slew_state = target.copy()
        self._filtered_target = target.copy()
        self.last_action_feedback = target.copy()
        self.hold_target = target.copy()
        self.chunk_player.reset()
        self.last_contract_action[:] = 0.0
        self.state = StationState.IDLE
        self.reason = action
        result = self._motion_result(
            True,
            action,
            action,
            action,
            state=self.state.value,
            target_values=target[indices],
            duration_s=time.monotonic() - started,
        )
        result["speed"] = float(use_speed)
        if pose_meta:
            result["pose_meta"] = dict(pose_meta)
        return result

    # -- control step --------------------------------------------------------------

    def build_obs(self, observations: dict | None = None) -> np.ndarray | None:
        return self.task.build_obs(observations=observations)

    def _eef_seed(self) -> np.ndarray:
        indices, _ = self.joint_layout()
        if not indices:
            return np.zeros(0, dtype=np.float64)
        return np.asarray(self.target, dtype=np.float64)[indices].copy()

    def _map_contract_row(
        self, raw: np.ndarray, obs: np.ndarray | None, *, q_seed: np.ndarray | None = None
    ) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1:
            raise PolicyFatal(f"policy returned invalid action row: {arr}")
        if self.action_space == "eef" and self.eef_mapper is not None and hasattr(self.eef_mapper, "solve_row"):
            try:
                mapped = np.asarray(
                    self.eef_mapper.solve_row(arr, self._eef_seed() if q_seed is None else q_seed),
                    dtype=np.float64,
                ).reshape(-1)
            except Exception as exc:  # noqa: BLE001 - PolicyFatal already carries IK failures
                if isinstance(exc, (PolicyFatal, SafetyError)):
                    raise
                raise PolicyFatal(f"eef mapping failed: {exc}") from exc
        elif self.action_space != "joint" or self.action_schema is not None:
            mapped = map_action_row(
                arr,
                joint_count=self.action_dim,
                expected_dim=self.action_dim,
                action_schema=self.action_schema,
                action_space=self.action_space,
                eef_mapper=self.eef_mapper,
                obs=obs,
            )
        else:
            mapped = arr
        if mapped.shape != (self.action_dim,) or not np.isfinite(mapped).all():
            raise PolicyFatal(
                f"policy returned invalid action: shape={mapped.shape}, expected ({self.action_dim},)"
            )
        return mapped

    def _map_chunk(self, raw: np.ndarray, obs: np.ndarray | None) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != self.raw_action_dim:
            raise PolicyFatal(
                f"policy returned invalid action chunk: shape={arr.shape}, "
                f"expected [H, {self.raw_action_dim}]"
            )
        if self.action_space == "eef" and self.eef_mapper is not None and hasattr(self.eef_mapper, "solve_chunk"):
            try:
                rows = np.asarray(self.eef_mapper.solve_chunk(arr, self._eef_seed()), dtype=np.float64)
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, (PolicyFatal, SafetyError)):
                    raise
                raise PolicyFatal(f"eef mapping failed: {exc}") from exc
            if rows.ndim != 2 or rows.shape != (arr.shape[0], self.action_dim) or not np.isfinite(rows).all():
                raise PolicyFatal(
                    f"eef->joint mapper returned invalid chunk shape {rows.shape}, "
                    f"expected ({arr.shape[0]}, {self.action_dim}) finite"
                )
            return rows
        rows = [self._map_contract_row(row, obs) for row in arr]
        return np.asarray(rows, dtype=np.float64)

    def _apply_contract_action(
        self,
        contract_action: np.ndarray,
        *,
        speed_scale: float,
        now: float,
        chunk_phase: str = "",
        obs_values: dict[str, Any] | None = None,
    ) -> StepResult:
        row = np.asarray(contract_action, dtype=np.float64).reshape(-1)
        if row.shape != (self.action_dim,) or not np.isfinite(row).all():
            raise PolicyFatal(
                f"invalid contract action: shape={row.shape}, expected ({self.action_dim},)"
            )
        _ = obs_values
        target = row.copy()
        if target.shape != (self.actuator_count,) or not np.isfinite(target).all():
            raise PolicyFatal(
                f"policy returned invalid target: shape={target.shape}, "
                f"expected ({self.actuator_count},)"
            )
        self.last_contract_action = row.copy()

        # Phase 2 station postprocess (contract v2): the model output is already scaled/clipped
        # by model-online; the robot applies window -> EMA -> slew -> level_offset -> limits.
        lower = upper = None
        if self.postprocess_ready is not None and self.postprocess_span is not None:
            lower = self.postprocess_ready - self.postprocess_span
            upper = self.postprocess_ready + self.postprocess_span
            target = (row + 1.0) * 0.5 * (upper - lower) + lower
        else:
            target = row.copy()

        # Generic optional low-pass filter (alpha=1.0 is a pass-through).
        if self.ema_alpha < 1.0:
            filtered = self.ema_alpha * target + (1.0 - self.ema_alpha) * self._filtered_target
            if lower is not None and upper is not None:
                filtered = np.clip(filtered, lower, upper)
            self._filtered_target = filtered
        else:
            filtered = target
            if lower is not None and upper is not None:
                filtered = np.clip(filtered, lower, upper)
        speed_cap = float(self.cfg.max_speed)
        if self.postprocess_max_speed is not None:
            speed_cap = min(speed_cap, self.postprocess_max_speed)
        rate = (
            self.dt
            * np.minimum(speed_cap, self.max_velocities)
            * max(0.0, float(speed_scale))
        )
        slewed = slew_limit(self._slew_state, filtered, rate)
        self._slew_state = clamp_target(slewed, self.limits)
        if self.postprocess_level_offset.size:
            slewed = slewed - self.postprocess_level_offset
        self.target = clamp_target(slewed, self.limits)
        self.last_action_feedback = self.target.copy()
        if hasattr(self.driver, "write_actuation"):
            self.driver.write_actuation(self.target, now=now)
        else:  # pragma: no cover - legacy driver without actuator API
            self.driver.command(self.target)
        self.last_tick = now
        self.last_command = now
        return StepResult(
            state=self.state.value,
            target=self.target.copy(),
            raw_action=row.copy(),
            active=True,
            chunk_phase=chunk_phase,
        )

    def _hold_target(self, now: float, reason: str = "") -> StepResult:
        """Hold ``self.hold_target`` while IDLE (home/ready after reset, last move target after move_joint)."""
        target = self.hold_target.copy()
        if not self.dry_run and hasattr(self.driver, "write_actuation"):
            self.driver.write_actuation(target, now=now)
        self.target = target.copy()
        self._slew_state = target.copy()
        self._filtered_target = target.copy()
        self.last_action_feedback = target.copy()
        self.last_contract_action[:] = 0.0
        self.last_tick = now
        self.last_command = now
        return StepResult(
            state=self.state.value, target=self.target.copy(), active=False, reason=reason
        )

    def _hold_ready(self, now: float, reason: str = "") -> StepResult:
        if not self.dry_run and hasattr(self.driver, "write_actuation"):
            self.driver.write_actuation(self.ready, now=now)
        self.target = self.ready.copy()
        self._slew_state = self.ready.copy()
        self._filtered_target = self.ready.copy()
        self.last_action_feedback = self.ready.copy()
        self.last_contract_action[:] = 0.0
        self.last_tick = now
        self.last_command = now
        return StepResult(
            state=self.state.value, target=self.target.copy(), active=False, reason=reason
        )

    def _read_observation(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        now: float,
        observations: dict | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        required = (
            self.task.required_parts()
            if hasattr(self.task, "required_parts")
            else {name: 0 for name in self.task.required_state_parts()}
        )
        provided = dict(observations or {})
        if "last_action" in required and provided.get("last_action") is None:
            width = int(required["last_action"]) or self.action_dim
            feedback = self.last_action_feedback
            if width <= feedback.size:
                provided["last_action"] = feedback[:width].copy()
        values = self.state_resolver.read(
            required,
            now=now,
            pos=pos,
            vel=vel,
            observations=provided,
        )
        obs = self.task.build_obs(observations=values)
        if obs is None:
            missing = sorted(
                name for name, width in required.items() if name not in values
            )
            raise StateUnavailable(missing or sorted(required))
        return obs, values

    def tick(
        self,
        pos: np.ndarray | None = None,
        vel: np.ndarray | None = None,
        *,
        observations: dict | None = None,
        now: float | None = None,
    ) -> StepResult:
        now = self.clock() if now is None else float(now)
        self.total_ticks += 1
        if self.last_command is not None and now - self.last_command > self.dt * 1.5:
            self.dropped_frames += 1

        if self.dry_run:
            return StepResult(state=self.state.value, active=False, reason="dry_run")

        if pos is None or vel is None:
            if hasattr(self.driver, "read_actuation"):
                _, pos, vel = self.driver.read_actuation()
            else:  # pragma: no cover
                _, pos, vel = self.driver.state()
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
        vel_arr = np.asarray(vel, dtype=np.float64).reshape(-1)
        if pos_arr.size != self.actuator_count:
            # Legacy callers passing joint-only state with grippers: pad gripper positions
            # from the last target.
            if pos_arr.size == self.joint_count:
                joined = self.target.copy()
                joined[: self.joint_count] = pos_arr
                pos_arr = joined
                vel_joined = np.zeros(self.actuator_count, dtype=np.float64)
                vel_joined[: self.joint_count] = vel_arr[: self.joint_count]
                vel_arr = vel_joined
            else:
                raise SafetyError(
                    f"actuation state has {pos_arr.size} values, expected {self.actuator_count}"
                )

        if self.state != StationState.RUNNING:
            if self.state == StationState.IDLE:
                self._hold_target(now)
                return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        if self.last_tick is not None and now - self.last_tick > self.cfg.watchdog_timeout_s:
            self.emergency_stop("watchdog timeout")
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        try:
            obs, obs_values = self._read_observation(pos_arr, vel_arr, now, observations)
        except StateUnavailable as exc:
            if self.chunk_player.active():
                sample = self.chunk_player.sample(now)
                if not sample.expired:
                    try:
                        return self._apply_contract_action(
                            sample.action,
                            speed_scale=sample.speed_scale,
                            now=now,
                            chunk_phase=sample.phase,
                            obs_values={},
                        )
                    except PolicyFatal:
                        pass
            self.observation_unavailable += 1
            res = self._hold_ready(now, reason=f"observation unavailable: {exc}")
            self.last_command = now
            return res
        except SafetyError as exc:
            self.emergency_stop(f"observation: {exc}")
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        # Feed observation ticks to window-based policies every tick (local, no network).
        executed, remaining = self.chunk_player.progress(now) if self.chunk_player.active() else (0, 0)
        observe = getattr(self.policy, "observe", None)
        if callable(observe):
            try:
                try:
                    observe(
                        obs,
                        timestamp=now,
                        executed=executed,
                        remaining=remaining,
                        commanded=np.asarray(self.target, dtype=np.float64).copy(),
                    )
                except TypeError:
                    observe(obs)
            except PolicyFatal as exc:
                self.policy_errors += 1
                self.emergency_stop(f"policy observe failed: {exc}")
                self.last_command = now
                return StepResult(
                    state=self.state.value,
                    target=self.target.copy(),
                    reason=self.reason,
                    policy_error=str(exc),
                )

        # Action-chunk playback: only call the policy when the chunk needs a refresh.
        if self.chunk_player.active() and not self.chunk_player.needs_refresh(now):
            sample = self.chunk_player.sample(now)
            if sample.expired:
                self.emergency_stop("action chunk starvation")
                self.last_command = now
                return StepResult(
                    state=self.state.value,
                    target=self.target.copy(),
                    reason=self.reason,
                    chunk_phase="starved",
                )
            try:
                return self._apply_contract_action(
                    sample.action,
                    speed_scale=sample.speed_scale,
                    now=now,
                    chunk_phase=sample.phase,
                    obs_values=obs_values,
                )
            except PolicyFatal as exc:
                self.policy_errors += 1
                self.emergency_stop(f"policy fatal: {exc}")
                self.last_command = now
                return StepResult(
                    state=self.state.value,
                    target=self.target.copy(),
                    reason=self.reason,
                    policy_error=str(exc),
                )

        try:
            raw = self.policy(obs)
            raw_arr = np.asarray(raw, dtype=np.float64)
        except PolicyUnavailable as exc:
            if getattr(exc, "result_unknown", False):
                # Timeout / protocol loss: the action may have executed upstream. Never
                # reuse the old observation or retry; stop safely and reset the session.
                self.policy_errors += 1
                self.emergency_stop(f"policy result unknown: {exc}")
                reset = getattr(self.policy, "reset_episode", None)
                if callable(reset):
                    try:
                        reset()
                    except Exception:  # noqa: BLE001 - reset is best effort after safe stop
                        pass
                self.last_command = now
                return StepResult(
                    state=self.state.value,
                    target=self.target.copy(),
                    reason=self.reason,
                    policy_error=str(exc),
                    result_unknown=True,
                )
            if self.chunk_player.active():
                sample = self.chunk_player.sample(now)
                if sample.expired:
                    self.policy_errors += 1
                    self.emergency_stop(f"action chunk starvation: {exc}")
                    self.last_command = now
                    return StepResult(
                        state=self.state.value,
                        target=self.target.copy(),
                        reason=self.reason,
                        policy_error=str(exc),
                        chunk_phase="starved",
                    )
                try:
                    return self._apply_contract_action(
                        sample.action,
                        speed_scale=sample.speed_scale,
                        now=now,
                        chunk_phase=sample.phase,
                        obs_values=obs_values,
                    )
                except PolicyFatal as fatal:
                    self.emergency_stop(f"policy fatal: {fatal}")
                    self.last_command = now
                    return StepResult(
                        state=self.state.value,
                        target=self.target.copy(),
                        reason=self.reason,
                        policy_error=str(fatal),
                    )
            self.policy_errors += 1
            self.policy_starve += 1
            if self.policy_starve > self.cfg.max_policy_starve:
                self.emergency_stop(f"policy starvation: {exc}")
                self.last_command = now
                return StepResult(
                    state=self.state.value,
                    target=self.target.copy(),
                    reason=self.reason,
                    policy_error=str(exc),
                )
            self.last_command = now
            return StepResult(
                state=self.state.value,
                target=self.target.copy(),
                active=True,
                reason="policy_unavailable",
                policy_error=str(exc),
            )
        except PolicyFatal as exc:
            self.policy_errors += 1
            self.emergency_stop(f"policy fatal: {exc}")
            self.last_command = now
            return StepResult(
                state=self.state.value,
                target=self.target.copy(),
                reason=self.reason,
                policy_error=str(exc),
            )
        except SafetyError as exc:
            self.emergency_stop(f"safety: {exc}")
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        try:
            if raw_arr.ndim == 2:
                action_hz = getattr(self.policy, "action_hz", None) or self.policy_action_hz
                rows = self._map_chunk(raw_arr, obs)
                start_offset = 0
                consumer = getattr(self.policy, "consume_install_offset", None)
                if callable(consumer):
                    try:
                        start_offset = int(consumer())
                    except Exception:  # noqa: BLE001
                        start_offset = 0
                self.chunk_player.push(
                    rows, now=now, action_hz=float(action_hz), start_offset=start_offset
                )
                sample = self.chunk_player.sample(now)
                self.policy_starve = 0
                return self._apply_contract_action(
                    sample.action,
                    speed_scale=sample.speed_scale,
                    now=now,
                    chunk_phase=sample.phase,
                    obs_values=obs_values,
                )
            action = self._map_contract_row(raw_arr, obs)
            self.chunk_player.reset()
            self.policy_starve = 0
        except PolicyFatal as exc:
            self.policy_errors += 1
            self.emergency_stop(f"policy fatal: {exc}")
            self.last_command = now
            return StepResult(
                state=self.state.value,
                target=self.target.copy(),
                reason=self.reason,
                policy_error=str(exc),
            )
        except SafetyError as exc:
            self.emergency_stop(f"safety: {exc}")
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        try:
            return self._apply_contract_action(
                action, speed_scale=1.0, now=now, obs_values=obs_values
            )
        except PolicyFatal as exc:
            self.policy_errors += 1
            self.emergency_stop(f"policy fatal: {exc}")
            self.last_command = now
            return StepResult(
                state=self.state.value,
                target=self.target.copy(),
                reason=self.reason,
                policy_error=str(exc),
            )

    def summary(self) -> dict:
        return {
            "state": self.state.value,
            "reason": self.reason,
            "ticks": self.total_ticks,
            "dropped_frames": self.dropped_frames,
            "policy_errors": self.policy_errors,
            "observation_unavailable": self.observation_unavailable,
            "switches": self.switches,
            "switch_failures": self.switch_failures,
            "task": self.task.name,
            "observation_dim": self.task.observation_dim,
            "action_dim": self.action_dim,
            "actuators": self.actuator_count,
            "chunks": {
                "received": self.chunk_player.chunks_received,
                "expired": self.chunk_player.chunks_expired,
                "phase": self.chunk_player.last_phase,
            },
        }
