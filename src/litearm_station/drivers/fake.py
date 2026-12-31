"""In-memory 7-DOF (+ optional gripper) driver for tests, dry-runs and setups."""

from __future__ import annotations

import numpy as np

from ..embodiment import EmbodimentDescription, resolve_embodiment
from .base import ActuatorSpec, ArmDriver, DriverError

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
        embodiment: str = "fake-7dof",
        gripper_range: list[float] | tuple[float, float] | None = None,
        gripper: float | None = None,
        target_bias: list[float] | tuple[float, ...] | float | None = None,
    ) -> None:
        self.max_joint_speed = float(max_joint_speed)
        self.read_only = bool(read_only)
        self.embodiment = str(embodiment or "fake-7dof")
        self._q = np.zeros(NUM_JOINTS) if q0 is None else np.asarray(q0, dtype=float).reshape(NUM_JOINTS).copy()
        if target_bias is None:
            self.target_bias = np.zeros(NUM_JOINTS, dtype=np.float64)
        elif isinstance(target_bias, (int, float)) and not isinstance(target_bias, bool):
            self.target_bias = np.full(NUM_JOINTS, float(target_bias), dtype=np.float64)
        else:
            arr = np.asarray(target_bias, dtype=np.float64).reshape(-1)
            if arr.size != NUM_JOINTS:
                raise ValueError(f"target_bias must have {NUM_JOINTS} values, got {arr.size}")
            self.target_bias = arr.copy()
        self._dq = np.zeros(NUM_JOINTS)
        self._target = self._q.copy()
        self._t = 0.0
        self._dt = float(control_dt)
        self._opened = False
        self._torque_off = False
        self.commands: list[np.ndarray] = []
        self._fault: str | None = None
        self._gripper_range = None if gripper_range is None else (float(gripper_range[0]), float(gripper_range[1]))
        self._gripper = 0.0 if gripper is None else float(gripper)
        self._gripper_target = self._gripper
        self._gripper_vel = 0.0

    def describe(self) -> EmbodimentDescription:
        return resolve_embodiment(
            self.embodiment,
            joint_count=NUM_JOINTS,
            home=self._q,
            max_velocity=self.max_joint_speed,
        )

    def actuation_spec(self) -> tuple[ActuatorSpec, ...]:
        specs = list(super().actuation_spec())
        if self._gripper_range is not None:
            lower, upper = self._gripper_range
            specs.append(
                ActuatorSpec(
                    name="gripper",
                    kind="gripper",
                    lower=lower,
                    upper=upper,
                    max_velocity=self.max_joint_speed,
                    unit="normalized",
                )
            )
        return tuple(specs)

    def open(self) -> None:
        self._opened = True

    def close(self) -> None:
        self._opened = False

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        return self._t, self._q + self.target_bias, self._dq.copy()

    def read_actuation(self) -> tuple[float, np.ndarray, np.ndarray]:
        if self._gripper_range is None:
            return self.state()
        pos = np.concatenate((self._q + self.target_bias, [self._gripper]))
        vel = np.concatenate((self._dq, [self._gripper_vel]))
        return self._t, pos, vel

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
            self.commands.append(np.asarray(q_target, dtype=float).copy())
        self._torque_off = False

    def write_actuation(self, target: np.ndarray, *, now: float | None = None) -> None:
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        spec = self.actuation_spec()
        if arr.shape != (len(spec),) or not np.isfinite(arr).all():
            raise DriverError(f"invalid actuator target: {arr}")
        self.command(arr[:NUM_JOINTS])
        if self._gripper_range is not None:
            self._gripper_target = float(arr[NUM_JOINTS])

    def tick(self) -> None:
        step = self.max_joint_speed * self._dt
        delta = np.clip(self._target - self._q, -step, step)
        prev = self._q.copy()
        self._q = self._q + delta
        self._dq = (self._q - prev) / self._dt if self._dt > 0 else np.zeros(NUM_JOINTS)
        if self._gripper_range is not None:
            prev_g = self._gripper
            g_delta = float(np.clip(self._gripper_target - self._gripper, -step, step))
            self._gripper = float(np.clip(self._gripper + g_delta, *self._gripper_range))
            self._gripper_vel = (self._gripper - prev_g) / self._dt if self._dt > 0 else 0.0
        self._t += self._dt

    def ramp_to_actuation(
        self, target: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3
    ) -> None:
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        spec = self.actuation_spec()
        if arr.shape != (len(spec),):
            raise DriverError(f"invalid actuator goal: {arr}")
        self.ramp_to(arr[:NUM_JOINTS], max_vel=max_vel, settle_s=settle_s)
        if self._gripper_range is not None:
            self._gripper_target = float(arr[NUM_JOINTS])
            self._gripper = float(arr[NUM_JOINTS])
            self._gripper_vel = 0.0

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
