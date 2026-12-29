"""In-memory 7-DOF driver for tests, dry-runs, and setups without hardware."""

from __future__ import annotations

import numpy as np

from ..embodiment import EmbodimentDescription, resolve_embodiment
from .base import ArmDriver, DriverError

NUM_JOINTS = 7
# Upper bound on recorded commands: the control loop commands every tick
# (50 Hz by default), so an unbounded list would grow by ~0.8 GB/day.
MAX_RECORDED_COMMANDS = 1000


class FakeArmDriver(ArmDriver):
    name = "fake"

    def __init__(
        self,
        max_joint_speed: float = 0.75,
        read_only: bool = False,
        q0: np.ndarray | None = None,
        control_dt: float = 0.02,
        ball_pos: np.ndarray | None = None,
        ball_vel: np.ndarray | None = None,
        embodiment: str = "fake-7dof",
    ) -> None:
        self.max_joint_speed = float(max_joint_speed)
        self.read_only = bool(read_only)
        self.embodiment = str(embodiment or "fake-7dof")
        self._q = np.zeros(NUM_JOINTS) if q0 is None else np.asarray(q0, dtype=float).copy()
        self._dq = np.zeros(NUM_JOINTS)
        self._target = self._q.copy()
        self._t = 0.0
        self._dt = float(control_dt)
        self._opened = False
        self._torque_off = False
        self.commands: list[np.ndarray] = []
        self._fault: str | None = None
        self._ball_pos = None if ball_pos is None else np.asarray(ball_pos, dtype=float)
        self._ball_vel = np.zeros(3) if ball_vel is None else np.asarray(ball_vel, dtype=float)
        self._episode_ball_pos = None if self._ball_pos is None else self._ball_pos.copy()
        self._episode_ball_vel = self._ball_vel.copy()

    def describe(self) -> EmbodimentDescription:
        return resolve_embodiment(
            self.embodiment,
            joint_count=NUM_JOINTS,
            home=self._q,
            max_velocity=self.max_joint_speed,
        )

    def open(self) -> None:
        self._opened = True

    def close(self) -> None:
        self._opened = False

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        return self._t, self._q.copy(), self._dq.copy()

    def command(self, q_target: np.ndarray) -> None:
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to command motors")
        if self._fault is not None:
            raise DriverError(f"driver fault active: {self._fault}")
        arr = np.asarray(q_target, dtype=float)
        if arr.shape != (NUM_JOINTS,) or not np.isfinite(arr).all():
            raise DriverError(f"invalid 7-DOF target: {arr}")
        self._target = arr.copy()
        if len(self.commands) < MAX_RECORDED_COMMANDS:
            self.commands.append(arr.copy())
        self._torque_off = False

    def tick(self) -> None:
        step = self.max_joint_speed * self._dt
        delta = np.clip(self._target - self._q, -step, step)
        prev = self._q.copy()
        self._q = self._q + delta
        self._dq = (self._q - prev) / self._dt if self._dt > 0 else np.zeros(NUM_JOINTS)
        self._t += self._dt
        if self._ball_pos is not None:
            self._ball_pos = self._ball_pos + self._ball_vel * self._dt
            self._ball_vel = self._ball_vel + np.array([0.0, 0.0, -9.81]) * self._dt

    def observation_parts(self) -> set[str]:
        if self._ball_pos is None:
            return set()
        return {"ball_pos", "ball_vel"}

    def observe_parts(self, parts) -> dict[str, np.ndarray | None]:
        result: dict[str, np.ndarray | None] = {}
        pos, vel = None, None
        if self._ball_pos is not None:
            pos, vel = self._ball_pos.copy(), self._ball_vel.copy()
        for name in parts:
            if name == "ball_pos":
                result[name] = pos
            elif name == "ball_vel":
                result[name] = vel
        return result

    def reset_episode(self) -> bool:
        if self.read_only or self._ball_pos is None:
            return False
        self._ball_pos = self._episode_ball_pos.copy() if self._episode_ball_pos is not None else self._ball_pos.copy()
        self._ball_vel = self._episode_ball_vel.copy() if self._episode_ball_vel is not None else np.zeros(3)
        return True

    def ramp_to(self, q_goal: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3) -> None:
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to move")
        goal = np.asarray(q_goal, dtype=float)
        if goal.shape != (NUM_JOINTS,):
            raise DriverError(f"invalid 7-DOF goal: {goal}")
        vel = max(1e-6, min(float(max_vel), self.max_joint_speed))
        max_delta = float(np.max(np.abs(goal - self._q)))
        steps = max(1, int(np.ceil(max_delta / (vel * self._dt))))
        start = self._q.copy()
        for i in range(1, steps + 1):
            self.command(start + (goal - start) * (i / steps))
            self.tick()
        self.command(goal)
        for _ in range(max(1, int(round(settle_s / self._dt)))):
            self.tick()

    def torque_off(self) -> None:
        self._torque_off = True

    @property
    def torque_is_off(self) -> bool:
        return self._torque_off

    def set_fault(self, reason: str | None) -> None:
        self._fault = reason

    @property
    def fault_reason(self) -> str | None:
        return self._fault

