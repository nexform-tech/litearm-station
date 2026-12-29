"""Generic robot driver interface (B13).

``RobotDriver`` generalizes the legacy 7-DOF ``ArmDriver`` contract:

* capability description via ``describe()`` (an
  :class:`litearm_station.embodiment.EmbodimentDescription`) and ``capabilities()``;
* optional ``estop()`` (defaults to ``torque_off()``) in addition to the existing
  ``open``/``close``/``state``/``command``/``tick``/``ramp_to``/``torque_off``
  methods so the current control loop keeps working unchanged;
* optional observation providers: ``observation_parts()`` lists extra state parts the
  driver can measure (e.g. an externally tracked object) and ``observe_parts(names)``
  returns them; ``reset_episode()`` is a generic per-episode hook.  These keep
  task-specific logic out of the core client.

External drivers are created through :func:`litearm_station.drivers.create_driver`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..embodiment import EmbodimentDescription, generic_embodiment


class DriverError(Exception):
    """Driver failed to open, communicate, or execute a safe command."""


class DriverPluginError(DriverError):
    """Driver plugin could not be found, loaded, or instantiated."""


@dataclass(frozen=True)
class DriverContext:
    """Everything a driver plugin factory needs to build a driver.

    Entry points in the ``litearm_station.drivers`` group must point to a
    callable ``factory(ctx: DriverContext) -> RobotDriver``.  ``options`` is the
    ``driver.config`` mapping from ``station.yaml`` (for built-in drivers it is
    pre-filled with the legacy ``driver``/``arms``/``station`` values and then
    overridden by ``driver.config``).
    """

    plugin: str
    options: Mapping[str, Any] = None  # type: ignore[assignment]
    read_only: bool = False
    cfg: Any = None
    home: np.ndarray | None = None
    max_joint_speed: float = 1.0

    def __post_init__(self) -> None:
        if self.options is None:
            object.__setattr__(self, "options", {})

    def option(self, name: str, default: Any = None) -> Any:
        return self.options.get(name, default)


class RobotDriver(ABC):
    """Base contract for every robot driver (arms, grippers, bases, ...)."""

    name: str = "robot"
    read_only: bool = False
    joint_count: int = 7

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Return ``(t, q, dq)`` with joint positions and velocities."""

    @abstractmethod
    def command(self, q_target: np.ndarray) -> None: ...

    @abstractmethod
    def tick(self) -> None: ...

    @abstractmethod
    def ramp_to(self, q_goal: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3) -> None: ...

    @abstractmethod
    def torque_off(self) -> None: ...

    def estop(self) -> None:
        """Emergency stop hook; defaults to dropping motor torque."""
        self.torque_off()

    @property
    def fault_reason(self) -> str | None:
        return None

    @property
    def embodiment_id(self) -> str:
        value = getattr(self, "embodiment", "") or self.name or "robot"
        return str(value)

    def describe(self) -> EmbodimentDescription:
        """Returns the embodiment description for this driver.

        Subclasses should override this with their concrete embodiment.  The
        default is a generic arm with ``joint_count`` joints so third-party
        drivers that only implement the legacy ``ArmDriver`` methods still work.
        """
        home = getattr(self, "home", None)
        if home is not None:
            try:
                home = tuple(float(v) for v in np.asarray(home, dtype=float).reshape(-1))
            except (TypeError, ValueError):
                home = None
        max_speed = getattr(self, "max_joint_speed", None)
        if max_speed is not None:
            try:
                max_speed = float(max_speed)
                if not math.isfinite(max_speed) or max_speed <= 0:
                    max_speed = None
            except (TypeError, ValueError):
                max_speed = None
        return generic_embodiment(
            self.embodiment_id,
            joint_count=max(1, int(getattr(self, "joint_count", 7) or 7)),
            home=home,
            max_velocity=max_speed,
        )

    def capabilities(self) -> dict[str, Any]:
        """JSON-serializable driver + embodiment capability snapshot."""
        caps = self.describe().to_capabilities()
        caps["driver"] = self.name
        caps["read_only"] = bool(self.read_only)
        return caps

    def observation_parts(self) -> set[str]:
        """Extra state part names this driver can measure (beyond q/dq/last_action)."""
        return set()

    def observe_parts(self, parts: Any) -> dict[str, np.ndarray | None]:
        """Returns the requested extra state parts; missing ones are omitted/None."""
        return {}

    def reset_episode(self) -> bool:
        """Generic per-episode reset hook (simulation resets its scene); default no-op."""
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


class ArmDriver(RobotDriver):
    """Backward-compatible 7-DOF arm driver base (mirrors LiteArmBaseDriver)."""

    joint_count: int = 7
