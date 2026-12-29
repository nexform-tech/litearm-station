"""Station state machine: IDLE -> RUNNING -> safe stop, plus model switching.

Model switch sequence (B12)::

    any -> stopping -> switching -> running
                       \\-> safe_stop  (any failure, never keeps driving)
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..policy_client import PolicyFatal, PolicyUnavailable
from .chunks import ChunkConfig, ChunkPlayer
from .safety import (
    EmaJointTargets,
    SafetyError,
    build_joint_limits,
    clamp_target,
    slew_limit,
)
from .tasks import EmbodimentTask, Task, make_task, map_action_row, normalize_action_schema, parse_state_spans

OBS_DIM = 27
ACTION_DIM = 7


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
    action_scale: float = 0.85
    ema_alpha: float = 0.3
    span: tuple[float, ...] | list[float] | np.ndarray = (0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16)
    watchdog_timeout_s: float = 0.5
    safe_stop: str = "home"
    max_policy_starve: int = 5
    home_speed: float = 0.35
    reach_radius_m: float = 0.20
    below_paddle_m: float = 0.12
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
    """Deterministic control step used by ``robot run`` and ``robot up``.

    The controller never sends a command when ``dry_run`` is set and always
    clamps policy targets through EMA, slew limit, and the safe joint window.
    """

    def __init__(
        self,
        driver,
        ready: np.ndarray,
        ready_center: np.ndarray,
        cfg: ControlConfig,
        *,
        policy: Callable[[np.ndarray], np.ndarray] | None = None,
        clock: Callable[[], float] = time.monotonic,
        dry_run: bool = False,
        task: Task | None = None,
        action_schema: dict | None = None,
        action_space: str = "joint",
        eef_mapper: Callable | None = None,
    ) -> None:
        self.driver = driver
        ready_arr = np.asarray(ready, dtype=np.float64).reshape(-1)
        if ready_arr.size < 1:
            raise SafetyError("ready pose must have at least one joint")
        self.ready = ready_arr
        self.ready_center = np.asarray(ready_center, dtype=np.float64).reshape(3)
        self.cfg = cfg
        self.policy = policy
        self.clock = clock
        self.dry_run = bool(dry_run)
        self.dt = 1.0 / float(cfg.control_hz)
        self.joint_count = int(self.ready.shape[0])
        self.action_dim = self.joint_count
        self.task = task or make_task(
            None, joint_count=self.joint_count, ready=self.ready, ready_center=self.ready_center
        )
        if self.task.action_dim != self.joint_count:
            raise SafetyError(
                f"task action_dim {self.task.action_dim} != joint_count {self.joint_count}"
            )
        self.action_schema = normalize_action_schema(action_schema)
        self.action_space = action_space or "joint"
        self.eef_mapper = eef_mapper
        span = np.asarray(cfg.span, dtype=np.float64).reshape(-1)
        if span.shape != (self.joint_count,):
            default_span = float(span[0]) if span.size else 0.15
            if not np.isfinite(default_span) or default_span <= 0:
                default_span = 0.15
            span = np.full(self.joint_count, default_span, dtype=np.float64)
        self.limits = build_joint_limits(self.ready, span)
        self.ema = EmaJointTargets(self.limits, cfg.ema_alpha)
        self.chunk_player = ChunkPlayer(
            ChunkConfig(
                hold_s=float(getattr(cfg, "chunk_hold_s", 0.2)),
                decelerate_s=float(getattr(cfg, "chunk_decelerate_s", 0.5)),
                timeout_s=float(getattr(cfg, "chunk_timeout_s", 1.0)),
                refresh_fraction=float(getattr(cfg, "chunk_refresh_fraction", 0.25)),
            ),
            action_dim=self.joint_count,
        )
        self.policy_action_hz = float(getattr(cfg, "policy_action_hz", 20.0))
        self.ema.reset(self.ready)
        self.state = StationState.IDLE
        self.reason = ""
        self.target = self.ready.copy()
        self.last_tick: float | None = None
        self.last_command: float | None = None
        self.policy_starve = 0
        self.policy_errors = 0
        self.dropped_frames = 0
        self.total_ticks = 0
        self._estop_generation = 0
        self._switch_generation = 0
        self.switches = 0
        self.switch_failures = 0

    # -- lifecycle -----------------------------------------------------------------

    def _adopt_policy_task(self, policy: Any) -> None:
        """Uses the model's ``embodiment_config`` state parts for observation assembly."""
        config = getattr(policy, "embodiment_config", None)
        if not isinstance(config, dict):
            return
        spans = parse_state_spans(config)
        if not spans:
            return
        task = EmbodimentTask(self.joint_count, spans)
        if task.action_dim != self.joint_count:
            return
        self.task = task

    def set_policy(self, policy: Callable[[np.ndarray], np.ndarray]) -> None:
        self.policy = policy
        self._adopt_policy_task(policy)

    def start(self) -> None:
        if self.dry_run:
            raise SafetyError("dry-run controller cannot start motion")
        if self.state == StationState.SWITCHING:
            raise SafetyError("model switch is in progress")
        if self.policy is None:
            raise SafetyError("no policy configured")
        self.chunk_player.reset()
        self.ema.reset(self.ready)
        self.target = self.ready.copy()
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
            self.driver.ramp_to(self.ready, max_vel=min(self.cfg.home_speed, self.cfg.max_speed))
            self.target = self.ready.copy()
        elif mode == "hold":
            _, q, _ = self.driver.state()
            self.driver.command(q)
            self.target = np.asarray(q, dtype=np.float64)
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
        """Stops and returns to the safe pose, then enters ``switching``.

        Must succeed before the old policy is released and the new one is opened.
        Raises ``SafetyError`` (state becomes ``error``) if the safe stop itself fails.
        """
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
        """Finishes a switch: installs the new policy and enters ``running``."""
        if self.state != StationState.SWITCHING:
            # An estop/stop replaced the switching state: keep that safe state and reason.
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
        self.chunk_player.reset()
        self.ema.reset(self.ready)
        self.target = self.ready.copy()
        self.reason = ""
        self.policy_starve = 0
        now = self.clock()
        self.last_tick = now
        self.last_command = now
        self.switches += 1
        self.state = StationState.RUNNING

    def fail_switch(self, reason: str) -> None:
        """Aborts a switch: drops the policy and stays in the safe-stop state."""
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
        self.driver.ramp_to(self.ready, max_vel=min(self.cfg.home_speed, self.cfg.max_speed))
        self.target = self.ready.copy()
        self.ema.reset(self.ready)
        self.state = StationState.IDLE
        self.reason = "home"

    def reset(self) -> None:
        self.ema.reset(self.ready)
        self.target = self.ready.copy()
        self.state = StationState.IDLE
        self.reason = "reset"

    # -- control step --------------------------------------------------------------

    def build_obs(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ball_pos: np.ndarray | None,
        ball_vel: np.ndarray | None,
        observations: dict | None = None,
    ) -> np.ndarray | None:
        return self.task.build_obs(
            q=q,
            dq=dq,
            ready=self.ready,
            ready_center=self.ready_center,
            last_raw=self.ema.last_raw,
            ball_pos=ball_pos,
            ball_vel=ball_vel,
            observations=observations,
        )

    def _map_policy_action(self, raw: np.ndarray, obs: np.ndarray | None) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1:
            raise PolicyFatal(f"policy returned invalid action: {arr}")
        if self.action_space != "joint" or self.action_schema is not None:
            mapped = map_action_row(
                arr,
                joint_count=self.joint_count,
                action_schema=self.action_schema,
                action_space=self.action_space,
                eef_mapper=self.eef_mapper,
                obs=obs,
            )
        else:
            mapped = arr
        if mapped.shape != (self.joint_count,) or not np.isfinite(mapped).all():
            raise PolicyFatal(
                f"policy returned invalid action: shape={mapped.shape}, "
                f"expected ({self.joint_count},)"
            )
        return mapped

    def _map_chunk(self, raw: np.ndarray, obs: np.ndarray | None) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise PolicyFatal(
                f"policy returned invalid action chunk: shape={arr.shape}, expected [H, {self.joint_count}]"
            )
        rows = [
            map_action_row(
                row,
                joint_count=self.joint_count,
                action_schema=self.action_schema,
                action_space=self.action_space,
                eef_mapper=self.eef_mapper,
                obs=obs,
            )
            for row in arr
        ]
        return np.asarray(rows, dtype=np.float64)

    def _apply_joint_action(
        self,
        action: np.ndarray,
        *,
        speed_scale: float,
        now: float,
        chunk_phase: str = "",
    ) -> StepResult:
        scaled = np.clip(action * self.cfg.action_scale, -1.0, 1.0)
        filtered = self.ema(scaled)
        rate = self.dt * self.cfg.max_speed * max(0.0, float(speed_scale))
        self.target = clamp_target(slew_limit(self.target, filtered, rate), self.limits)
        self.driver.command(self.target)
        self.last_tick = now
        self.last_command = now
        return StepResult(
            state=self.state.value,
            target=self.target.copy(),
            raw_action=scaled,
            active=True,
            chunk_phase=chunk_phase,
        )

    def tick(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        ball_pos: np.ndarray | None = None,
        ball_vel: np.ndarray | None = None,
        observations: dict | None = None,
        now: float | None = None,
    ) -> StepResult:
        now = self.clock() if now is None else float(now)
        self.total_ticks += 1
        if self.last_command is not None and now - self.last_command > self.dt * 1.5:
            self.dropped_frames += 1

        if self.dry_run:
            return StepResult(state=self.state.value, active=False, reason="dry_run")

        if self.state != StationState.RUNNING:
            if self.state == StationState.IDLE:
                # Hold the ready pose while idle.
                self.driver.command(self.ready)
                self.target = self.ready.copy()
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        if self.last_tick is not None and now - self.last_tick > self.cfg.watchdog_timeout_s:
            self.emergency_stop("watchdog timeout")
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), reason=self.reason)

        obs = self.build_obs(q, dq, ball_pos, ball_vel, observations)
        if obs is None and not self.chunk_player.active():
            # No valid ball measurement: hold ready, do not advance the policy.
            self.driver.command(self.ready)
            self.target = self.ready.copy()
            self.ema.reset(self.ready)
            self.last_tick = now
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), active=False)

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
            return self._apply_joint_action(
                sample.action, speed_scale=sample.speed_scale, now=now, chunk_phase=sample.phase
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
                return self._apply_joint_action(
                    sample.action,
                    speed_scale=sample.speed_scale,
                    now=now,
                    chunk_phase=sample.phase,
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
                return self._apply_joint_action(
                    sample.action,
                    speed_scale=sample.speed_scale,
                    now=now,
                    chunk_phase=sample.phase,
                )
            action = self._map_policy_action(raw_arr, obs)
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

        return self._apply_joint_action(action, speed_scale=1.0, now=now)

    def summary(self) -> dict:
        return {
            "state": self.state.value,
            "reason": self.reason,
            "ticks": self.total_ticks,
            "dropped_frames": self.dropped_frames,
            "policy_errors": self.policy_errors,
            "switches": self.switches,
            "switch_failures": self.switch_failures,
            "task": self.task.name,
            "observation_dim": self.task.observation_dim,
            "action_dim": self.action_dim,
            "chunks": {
                "received": self.chunk_player.chunks_received,
                "expired": self.chunk_player.chunks_expired,
                "phase": self.chunk_player.last_phase,
            },
        }
