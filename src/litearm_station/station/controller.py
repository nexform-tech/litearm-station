"""Station state machine: IDLE -> RUNNING -> safe stop, plus model switching.

Model switch sequence (B12)::

    any -> stopping -> switching -> running
                       \\-> safe_stop  (any failure, never keeps driving)
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..policy_client import PolicyFatal, PolicyUnavailable
from .safety import (
    EmaJointTargets,
    SafetyError,
    build_joint_limits,
    clamp_target,
    slew_limit,
)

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


@dataclass
class StepResult:
    state: str
    target: np.ndarray | None = None
    raw_action: np.ndarray | None = None
    active: bool = False
    reason: str = ""
    policy_error: str = ""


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
    ) -> None:
        self.driver = driver
        self.ready = np.asarray(ready, dtype=np.float64).reshape(7)
        self.ready_center = np.asarray(ready_center, dtype=np.float64).reshape(3)
        self.cfg = cfg
        self.policy = policy
        self.clock = clock
        self.dry_run = bool(dry_run)
        self.dt = 1.0 / float(cfg.control_hz)
        self.limits = build_joint_limits(self.ready, np.asarray(cfg.span, dtype=np.float64))
        self.ema = EmaJointTargets(self.limits, cfg.ema_alpha)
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

    def set_policy(self, policy: Callable[[np.ndarray], np.ndarray]) -> None:
        self.policy = policy

    def start(self) -> None:
        if self.dry_run:
            raise SafetyError("dry-run controller cannot start motion")
        if self.state == StationState.SWITCHING:
            raise SafetyError("model switch is in progress")
        if self.policy is None:
            raise SafetyError("no policy configured")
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
        if self.policy is None or not callable(self.policy):
            self._fail_switch_state("no policy configured")
            raise SafetyError(self.reason)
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
    ) -> np.ndarray | None:
        if ball_pos is None or ball_vel is None:
            return None
        obs = np.concatenate(
            (
                np.asarray(q, dtype=np.float64) - self.ready,
                np.asarray(dq, dtype=np.float64),
                np.asarray(ball_pos, dtype=np.float64) - self.ready_center,
                np.asarray(ball_vel, dtype=np.float64),
                self.ema.last_raw.astype(np.float64),
            )
        )
        if obs.shape != (OBS_DIM,) or not np.isfinite(obs).all():
            raise SafetyError("observation is invalid or non-finite")
        return obs.astype(np.float32)

    def tick(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        *,
        ball_pos: np.ndarray | None = None,
        ball_vel: np.ndarray | None = None,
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

        obs = self.build_obs(q, dq, ball_pos, ball_vel)
        if obs is None:
            # No valid ball measurement: hold ready, do not advance the policy.
            self.driver.command(self.ready)
            self.target = self.ready.copy()
            self.ema.reset(self.ready)
            self.last_tick = now
            self.last_command = now
            return StepResult(state=self.state.value, target=self.target.copy(), active=False)

        try:
            raw = np.asarray(self.policy(obs), dtype=np.float64).reshape(-1)
            if raw.shape != (ACTION_DIM,) or not np.isfinite(raw).all():
                raise PolicyFatal(f"policy returned invalid action: {raw}")
            self.policy_starve = 0
        except PolicyUnavailable as exc:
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

        scaled = np.clip(raw * self.cfg.action_scale, -1.0, 1.0)
        filtered = self.ema(scaled)
        rate = self.dt * self.cfg.max_speed
        self.target = clamp_target(slew_limit(self.target, filtered, rate), self.limits)
        self.driver.command(self.target)
        self.last_tick = now
        self.last_command = now
        return StepResult(
            state=self.state.value,
            target=self.target.copy(),
            raw_action=scaled,
            active=True,
        )

    def summary(self) -> dict:
        return {
            "state": self.state.value,
            "reason": self.reason,
            "ticks": self.total_ticks,
            "dropped_frames": self.dropped_frames,
            "policy_errors": self.policy_errors,
            "switches": self.switches,
            "switch_failures": self.switch_failures,
        }
