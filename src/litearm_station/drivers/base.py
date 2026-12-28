"""Common 7-DOF arm driver interface used by the station control loop."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class DriverError(Exception):
    """Driver failed to open, communicate, or execute a safe command."""


class ArmDriver(ABC):
    """Minimal 7-DOF driver contract (mirrors litearm_driver's LiteArmBaseDriver)."""

    name: str = "arm"
    read_only: bool = False

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Return ``(t, q, dq)`` with 7 joint positions and velocities."""

    @abstractmethod
    def command(self, q_target: np.ndarray) -> None: ...

    @abstractmethod
    def tick(self) -> None: ...

    @abstractmethod
    def ramp_to(self, q_goal: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3) -> None: ...

    @abstractmethod
    def torque_off(self) -> None: ...

    @property
    def fault_reason(self) -> str | None:
        return None

    def ball_state(self) -> tuple[np.ndarray, np.ndarray] | None:
        return None

    def reset_ball(self, pos: np.ndarray, vel: np.ndarray | None = None) -> bool:
        """Place the ball for a new episode; returns False when the driver has no ball."""
        return False

    def mujoco_scene_snapshot(self):
        """Optional ``(model, qpos, qvel, time)`` copy for offscreen MuJoCo rendering."""
        return None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False
