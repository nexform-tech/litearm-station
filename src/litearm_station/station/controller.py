"""Station state machine: IDLE -> RUNNING -> safe stop, plus model switching.

The controller operates on an **actuator target vector** in ``actuation_spec``
order (joints + optional grippers).  It runs one fixed pipeline per tick:

1. current actuator state (``pos``/``vel`` in actuator-spec order);
2. observation pipeline (core body parts + provider plugins + adapter parts);
3. policy call over the contract session -> contract action row/chunk;
4. action adapter translation -> absolute actuator target vector;
5. generic safety (hard actuator limits, rate limit, optional EMA, chunk
   starvation policy);
6. ``driver.write_actuation(target)``.

No task or model semantics live here; those belong to action-adapter and
observation-provider plugins.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..actions import AbsoluteActuationAdapter, ActionAdapter, ActionAdapterError
from ..observations import ObservationPipeline, ObservationUnavailable
from ..policy_client import PolicyFatal, PolicyUnavailable
from .chunks import ChunkConfig, ChunkPlayer
from .safety import SafetyError, clamp_target, slew_limit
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
    # Generic optional low-pass filter (1.0 = no smoothing).  Task-specific
    # scaling/EMA windows belong to action adapters.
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


@dataclass
class StepResult:
    state: str
    target: np.ndarray | None = None
    raw_action: np.ndarray | None = None
    active: bool = False
    reason: str = ""
    policy_error: str = ""
    chunk_phase: str = ""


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
        action_adapter: ActionAdapter | None = None,
        observation_pipeline: ObservationPipeline | None = None,
        actuation_spec=None,
        action_schema: dict | None = None,
        action_space: str = "joint",
        eef_mapper: Callable | None = None,
        action_dim: int | None = None,
        ready_center: np.ndarray | None = None,  # deprecated; observation providers own this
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
        self.limits = np.column_stack(
            ([float(a.lower) for a in self.actuation], [float(a.upper) for a in self.actuation])
        )
        self.max_velocities = np.asarray(
            [float(a.max_velocity) for a in self.actuation], dtype=np.float64
        )
        self.task = task or make_task(
            None,
            joint_count=self.joint_count,
            ready=self.ready,
            ready_center=ready_center,
            action_width=self.action_dim,
        )
        if self.task.action_dim != self.action_dim:
            raise SafetyError(
                f"task action_dim {self.task.action_dim} != expected {self.action_dim}"
            )
        self.action_schema = normalize_action_schema(action_schema)
        self.action_space = action_space or "joint"
        self.eef_mapper = eef_mapper
        self.observation_pipeline = observation_pipeline or ObservationPipeline(
            actuation=self.actuation, action_width=self.action_dim
        )
        if action_adapter is None:
            adapter = AbsoluteActuationAdapter()
            adapter.configure(
                model=None, actuation=self.actuation, config={"ready": self.ready.tolist()}
            )
            action_adapter = adapter
        self.action_adapter: ActionAdapter = action_adapter
        self.ema_alpha = float(cfg.ema_alpha)
        if not 0 < self.ema_alpha <= 1.0:
            raise SafetyError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")
        self._filtered_target = self.ready.copy()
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
        self.target = self.ready.copy()
        self.last_contract_action[:] = 0.0
        reset = getattr(self.action_adapter, "reset", None)
        if callable(reset):
            reset()

    def _adopt_policy_task(self, policy: Any) -> None:
        """Uses the model's ``embodiment_config`` state parts for observation assembly."""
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

    def set_action_adapter(self, adapter: ActionAdapter) -> None:
        self.action_adapter = adapter
        reset = getattr(adapter, "reset", None)
        if callable(reset):
            reset()

    def set_observation_pipeline(self, pipeline: ObservationPipeline) -> None:
        self.observation_pipeline = pipeline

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
        elif mode == "hold":
            _, pos, _ = self.driver.read_actuation()
            self.driver.write_actuation(np.asarray(pos, dtype=np.float64), now=self.clock())
            self.target = np.asarray(pos, dtype=np.float64).copy()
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
        self._filtered_target = self.ready.copy()
        self.chunk_player.reset()
        self.last_contract_action[:] = 0.0
        reset = getattr(self.action_adapter, "reset", None)
        if callable(reset):
            reset()
        self.state = StationState.IDLE
        self.reason = "home"

    def reset(self) -> None:
        self._filtered_target = self.ready.copy()
        self.target = self.ready.copy()
        self.chunk_player.reset()
        self.last_contract_action[:] = 0.0
        reset = getattr(self.action_adapter, "reset", None)
        if callable(reset):
            reset()
        self.state = StationState.IDLE
        self.reason = "reset"

    # -- control step --------------------------------------------------------------

    def build_obs(self, observations: dict | None = None) -> np.ndarray | None:
        return self.task.build_obs(observations=observations)

    def _map_contract_row(self, raw: np.ndarray, obs: np.ndarray | None) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1:
            raise PolicyFatal(f"policy returned invalid action row: {arr}")
        if self.action_space != "joint" or self.action_schema is not None:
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
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != self.action_dim:
            raise PolicyFatal(
                f"policy returned invalid action chunk: shape={arr.shape}, "
                f"expected [H, {self.action_dim}]"
            )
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
        try:
            raw_target = self.action_adapter.to_target(
                row, obs=dict(obs_values or {}), now=now
            )
        except ActionAdapterError as exc:
            raise PolicyFatal(f"action adapter error: {exc}") from exc
        except SafetyError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PolicyFatal(f"action adapter failed: {type(exc).__name__}: {exc}") from exc
        target = np.asarray(raw_target, dtype=np.float64).reshape(-1)
        if target.shape != (self.actuator_count,) or not np.isfinite(target).all():
            raise PolicyFatal(
                f"action adapter returned invalid target: shape={target.shape}, "
                f"expected ({self.actuator_count},)"
            )
        self.last_contract_action = row.copy()

        # Generic optional low-pass filter (alpha=1.0 is a pass-through).
        if self.ema_alpha < 1.0:
            filtered = self.ema_alpha * target + (1.0 - self.ema_alpha) * self._filtered_target
            self._filtered_target = filtered
        else:
            filtered = target
        rate = (
            self.dt
            * np.minimum(float(self.cfg.max_speed), self.max_velocities)
            * max(0.0, float(speed_scale))
        )
        slewed = slew_limit(self.target, filtered, rate)
        self.target = clamp_target(slewed, self.limits)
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

    def _hold_ready(self, now: float, reason: str = "") -> StepResult:
        if not self.dry_run and hasattr(self.driver, "write_actuation"):
            self.driver.write_actuation(self.ready, now=now)
        self.target = self.ready.copy()
        self._filtered_target = self.ready.copy()
        self.last_contract_action[:] = 0.0
        reset = getattr(self.action_adapter, "reset", None)
        if callable(reset):
            reset()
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
        adapter_extra: dict[str, Any] = {}
        hook = getattr(self.action_adapter, "observation_parts", None)
        if callable(hook):
            try:
                adapter_extra = dict(
                    hook(
                        obs_contract={
                            "last_action": self.last_contract_action.copy(),
                            "pos": pos,
                            "vel": vel,
                            "now": now,
                        },
                        now=now,
                    )
                    or {}
                )
            except Exception as exc:  # noqa: BLE001
                raise SafetyError(f"action adapter observation_parts failed: {exc}") from exc
        extra = dict(adapter_extra)
        if observations:
            extra.update(observations)
        samples = self.observation_pipeline.read(
            required,
            now=now,
            pos=pos,
            vel=vel,
            last_action=self.last_contract_action,
            extra=extra,
        )
        values = {name: sample.value.copy() for name, sample in samples.items()}
        obs = self.task.build_obs(observations=values)
        if obs is None:
            missing = sorted(
                name for name, width in required.items() if name not in values
            )
            raise ObservationUnavailable(missing or sorted(required))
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
                self._hold_ready(now)
                return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        if self.last_tick is not None and now - self.last_tick > self.cfg.watchdog_timeout_s:
            self.emergency_stop("watchdog timeout")
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        try:
            obs, obs_values = self._read_observation(pos_arr, vel_arr, now, observations)
        except ObservationUnavailable as exc:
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
            if self.chunk_player.active():
                sample = self.chunk_player.sample(now)
                self.policy_errors += 1
                if sample.expired:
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
                self.chunk_player.push(rows, now=now, action_hz=float(action_hz))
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
            "action_adapter": getattr(self.action_adapter, "name", type(self.action_adapter).__name__),
            "chunks": {
                "received": self.chunk_player.chunks_received,
                "expired": self.chunk_player.chunks_expired,
                "phase": self.chunk_player.last_phase,
            },
        }
