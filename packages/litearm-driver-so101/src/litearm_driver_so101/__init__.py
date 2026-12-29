"""Simulated second-vendor driver plugin: SO-101 6-DOF follower arm.

This driver needs no hardware or model files; it integrates the same ``RobotDriver``
contract and joint limits as a real SO-101 follower, so binding, Live View model
selection, action-chunk playback and the certification suite can be verified in
simulation before touching hardware.
"""

from __future__ import annotations

import time

import numpy as np

from litearm_station.embodiment import EmbodimentDescription, resolve_embodiment
from litearm_station.drivers.base import DriverContext, DriverError, RobotDriver

NUM_JOINTS = 6


class So101SimDriver(RobotDriver):
    name = "so101"

    def __init__(
        self,
        *,
        port: str = "sim",
        read_only: bool = False,
        max_joint_speed: float = 0.8,
        q0: np.ndarray | list[float] | None = None,
        control_dt: float = 0.02,
        embodiment: str = "so101",
    ) -> None:
        self.port = str(port or "sim")
        self.read_only = bool(read_only)
        self.max_joint_speed = float(max_joint_speed)
        self.embodiment = str(embodiment or "so101")
        self.joint_count = NUM_JOINTS
        if q0 is None:
            self._q = np.array([0.0, -0.5, 0.8, -0.3, 0.0, 0.2], dtype=float)
        else:
            self._q = np.asarray(q0, dtype=float).reshape(NUM_JOINTS).copy()
        desc = resolve_embodiment(
            self.embodiment, joint_count=NUM_JOINTS, max_velocity=self.max_joint_speed
        )
        self._limits = np.column_stack((desc.joint_lower, desc.joint_upper))
        self._q = np.clip(self._q, self._limits[:, 0], self._limits[:, 1])
        self.home = self._q.copy()
        self._dq = np.zeros(NUM_JOINTS)
        self._target = self._q.copy()
        self._t = 0.0
        self._dt = float(control_dt)
        self._opened = False
        self._torque_off = False
        self._fault: str | None = None
        self._fault_after_s: float | None = None
        self.commands: list[np.ndarray] = []

    def describe(self) -> EmbodimentDescription:
        return resolve_embodiment(
            self.embodiment,
            joint_count=NUM_JOINTS,
            home=self._q if hasattr(self, "_q") else None,
            max_velocity=self.max_joint_speed,
        )

    def capabilities(self) -> dict:
        caps = super().capabilities()
        caps["port"] = self.port
        return caps

    def open(self) -> None:
        self._opened = True

    def close(self) -> None:
        self._opened = False

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        if not self._opened:
            raise DriverError("driver is not open")
        if self._fault_after_s is not None and self._t >= self._fault_after_s and self._fault is None:
            self._fault = "simulated upstream link loss"
        return self._t, self._q.copy(), self._dq.copy()

    def command(self, q_target: np.ndarray) -> None:
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to command motors")
        if self._fault is not None:
            raise DriverError(f"driver fault active: {self._fault}")
        arr = np.asarray(q_target, dtype=float).reshape(-1)
        if arr.shape != (NUM_JOINTS,) or not np.isfinite(arr).all():
            raise DriverError(f"invalid {NUM_JOINTS}-DOF target: {arr}")
        if np.any(arr < self._limits[:, 0] - 1e-9) or np.any(arr > self._limits[:, 1] + 1e-9):
            raise DriverError(f"command outside SO-101 joint limits: {arr.tolist()}")
        self._target = arr.copy()
        self._torque_off = False
        if len(self.commands) < 1000:
            self.commands.append(arr.copy())

    def tick(self) -> None:
        step = self.max_joint_speed * self._dt
        delta = np.clip(self._target - self._q, -step, step)
        prev = self._q.copy()
        self._q = self._q + delta
        self._dq = (self._q - prev) / self._dt if self._dt > 0 else np.zeros(NUM_JOINTS)
        self._t += self._dt

    def ramp_to(self, q_goal: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3) -> None:
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to move")
        goal = np.asarray(q_goal, dtype=float).reshape(NUM_JOINTS)
        if not np.isfinite(goal).all():
            raise DriverError("goal pose is not finite")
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

    def set_fault_after(self, seconds: float | None) -> None:
        self._fault_after_s = seconds

    @property
    def fault_reason(self) -> str | None:
        return self._fault


def create_so101_driver(ctx: DriverContext) -> RobotDriver:
    allowed = {"port", "read_only", "max_joint_speed", "q0", "control_dt", "embodiment"}
    unknown = sorted(set(ctx.options) - allowed)
    if unknown:
        from litearm_station.drivers.base import DriverPluginError

        raise DriverPluginError(
            f"unknown option(s) for driver plugin 'so101': {', '.join(unknown)}"
        )
    options = dict(ctx.options)
    options["read_only"] = ctx.read_only
    options.setdefault("max_joint_speed", ctx.max_joint_speed)
    return So101SimDriver(**options)  # type: ignore[arg-type]


__all__ = ["NUM_JOINTS", "So101SimDriver", "create_so101_driver"]


def create(ctx: DriverContext) -> RobotDriver:
    """Entry point factory for the ``so101`` driver plugin."""
    return create_so101_driver(ctx)


__all__.append("create")
