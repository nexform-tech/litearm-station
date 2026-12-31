"""Generic robot driver interface (actuator based).

``RobotDriver`` is the hardware contract used by the station control loop:

* ``actuation_spec()`` lists the actuators the driver can read and command
  (joints and grippers) with their limits, units and velocity ratings;
* ``read_actuation()`` returns ``(t, pos[N], vel[N])`` in actuator-spec order;
* ``write_actuation(target, now=...)`` commands a float ``target[N]`` vector.

Legacy drivers that only implement the 7-DOF ``state()``/``command()``/
``ramp_to()`` methods keep working: the default ``actuation_spec()`` is derived
from ``describe().joints`` and the default ``read_actuation()``/``write_actuation()``
adapt the legacy joint methods.  A driver that advertises grippers in
``actuation_spec()`` must override the actuation methods (the legacy adapter
refuses to silently drop gripper commands).

Drivers may optionally expose extra local state parts (for example a simulation
scene value) through ``local_state_parts()`` / ``read_local_state_parts()``; the
core only requests part names declared by the model's ``embodiment_config``.

External drivers are created through :func:`litearm_station.drivers.create_driver`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np

from ..embodiment import ActuatorSpec, EmbodimentDescription, generic_embodiment


class DriverError(Exception):
    """Driver failed to open, communicate, or execute a safe command."""


class DriverPluginError(DriverError):
    """Driver plugin could not be found, loaded, or instantiated."""


@dataclass(frozen=True)
class DriverContext:
    """Everything a driver plugin factory needs to build a driver.

    Registered driver targets (see ``litearm_station.drivers.DRIVER_PLUGIN_REGISTRY``)
    must point to a callable ``factory(ctx: DriverContext) -> RobotDriver``.  ``options`` is the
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
        """Return ``(t, q, dq)`` with joint positions and velocities (legacy)."""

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

    # -- actuator interface --------------------------------------------------------

    def actuation_spec(self) -> tuple[ActuatorSpec, ...]:
        """Actuators this driver commands, in read/write vector order.

        The default derives joint actuators from ``describe()`` so legacy
        joint-only drivers work unchanged.  Drivers with grippers override this.
        """
        desc = self.describe()
        joint_speeds = [j.velocity for j in desc.joints if j.velocity is not None]
        default_speed = min(joint_speeds) if joint_speeds else 1.0
        return tuple(
            ActuatorSpec(
                name=joint.name,
                kind="joint",
                lower=float(joint.lower),
                upper=float(joint.upper),
                max_velocity=float(joint.velocity if joint.velocity is not None else default_speed),
                unit="rad",
            )
            for joint in desc.joints
        )

    def _legacy_joint_shapes(self) -> tuple[int, int]:
        spec = self.actuation_spec()
        joint_total = sum(1 for a in spec if a.kind == "joint")
        return len(spec), joint_total

    def read_actuation(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Return ``(t, pos[N], vel[N])`` in ``actuation_spec()`` order.

        Default adapts the legacy ``state()`` joint tuple; it refuses vectors
        whose width does not match the actuation spec (e.g. an advertised
        gripper without a reader).
        """
        spec = self.actuation_spec()
        t, q, dq = self.state()
        pos = np.asarray(q, dtype=np.float64).reshape(-1)
        vel = np.asarray(dq, dtype=np.float64).reshape(-1)
        if pos.shape != (len(spec),) or vel.shape != (len(spec),):
            raise DriverError(
                f"driver {self.name!r} returned state width {pos.size}/{vel.size}, "
                f"actuation_spec() expects {len(spec)} (override read_actuation for grippers)"
            )
        return float(t), pos.copy(), vel.copy()

    def write_actuation(self, target: np.ndarray, *, now: float | None = None) -> None:
        """Command actuator targets ``target[N]`` in ``actuation_spec()`` order.

        Default adapts to legacy ``command(q_target)`` for joint-only specs and
        refuses to silently ignore gripper actuators.
        """
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        spec = self.actuation_spec()
        if arr.shape != (len(spec),):
            raise DriverError(
                f"driver {self.name!r} target has {arr.size} values, expected {len(spec)}"
            )
        if not np.isfinite(arr).all():
            raise DriverError(f"driver {self.name!r} target contains non-finite values")
        grippers = [a.name for a in spec if a.kind == "gripper"]
        if grippers:
            raise DriverError(
                f"driver {self.name!r} advertises gripper actuator(s) {grippers} but does not "
                "implement write_actuation()"
            )
        self.command(arr)

    def ramp_to_actuation(
        self, target: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3
    ) -> None:
        """Smoothly move to an actuator target vector (safe-stop ``home``)."""
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        spec = self.actuation_spec()
        if arr.shape != (len(spec),):
            raise DriverError(
                f"driver {self.name!r} target has {arr.size} values, expected {len(spec)}"
            )
        if any(a.kind == "gripper" for a in spec):
            raise DriverError(
                f"driver {self.name!r} must implement ramp_to_actuation() for grippers"
            )
        self.ramp_to(arr, max_vel=max_vel, settle_s=settle_s)

    def pose_ik_solver(self):
        """Optional local pose IK/FK capability (see ``station.kinematics``).

        Drivers without a local kinematics model keep the default ``None``;
        point-to-point ``move_joint`` still works and ``move_pose`` reports
        ``pose_ik_unavailable``.
        """
        return None

    def capabilities(self) -> dict[str, Any]:
        """JSON-serializable driver + embodiment capability snapshot."""
        caps = self.describe().to_capabilities()
        caps["driver"] = self.name
        caps["read_only"] = bool(self.read_only)
        try:
            caps["actuators"] = [spec.to_dict() for spec in self.actuation_spec()]
        except Exception:  # noqa: BLE001 - capability snapshot must stay JSON-safe
            caps["actuators"] = []
        try:
            solver = self.pose_ik_solver()
            caps["pose_ik"] = solver is not None
            caps["pose_frames"] = [str(f) for f in getattr(solver, "frames", ()) or ()]
        except Exception:  # noqa: BLE001 - capability snapshot must stay JSON-safe
            caps["pose_ik"] = False
            caps["pose_frames"] = []
        return caps

    def scene_snapshot(self):
        """Optional immutable scene snapshot for camera plugins."""
        return None

    def local_state_parts(self) -> dict[str, int]:
        """Optional extra state parts this driver can supply locally (name -> width)."""
        return {}

    def read_local_state_parts(self, parts=None) -> dict[str, Any]:
        """Read configured local state parts; drivers without local state raise."""
        raise DriverError(f"driver {self.name!r} provides no local state parts")

    def reset_episode(self) -> bool:
        """Optional per-episode driver-side reset hook; returns whether anything was reset."""
        return False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


class ArmDriver(RobotDriver):
    """Backward-compatible 7-DOF arm driver base (mirrors LiteArmBaseDriver)."""

    joint_count: int = 7
