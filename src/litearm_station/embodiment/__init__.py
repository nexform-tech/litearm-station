"""Embodiment descriptions (B13).

An embodiment describes what a robot physically is: joints and their limits,
grippers, arm count / mobile base flags, supported action spaces, camera roles
and the home pose.  Drivers return one from ``describe()``; later batches
(B14) will drive observation construction and action mapping from it instead
of hard-coding one model's observation layout.

This module only defines the description model and the built-in embodiments;
it does not change the control loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

__all__ = [
    "ActuatorSpec",
    "EmbodimentDescription",
    "GripperSpec",
    "JointSpec",
    "LITEARM_JOINT_SPECS",
    "builtin_embodiments",
    "generic_embodiment",
    "get_embodiment",
    "SO101_JOINT_SPECS",
    "litearm_pingpong_embodiment",
    "so101_embodiment",
    "register_embodiment",
    "resolve_embodiment",
    "unregister_embodiment",
]


@dataclass(frozen=True)
class ActuatorSpec:
    """One commandable actuator: a joint (rad) or a gripper (model unit)."""

    name: str
    kind: str  # "joint" | "gripper"
    lower: float
    upper: float
    max_velocity: float
    unit: str = "rad"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("actuator name must not be empty")
        if self.kind not in ("joint", "gripper"):
            raise ValueError(f"actuator kind must be 'joint' or 'gripper', got {self.kind!r}")
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise ValueError(f"actuator {self.name!r} limits must be finite")
        if self.lower >= self.upper:
            raise ValueError(
                f"actuator {self.name!r} lower limit {self.lower} must be < upper {self.upper}"
            )
        if not math.isfinite(self.max_velocity) or self.max_velocity <= 0:
            raise ValueError(f"actuator {self.name!r} max_velocity must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "lower": self.lower,
            "upper": self.upper,
            "max_velocity": self.max_velocity,
            "unit": self.unit,
        }


@dataclass(frozen=True)
class JointSpec:
    """One actuated joint with its position limits and optional ratings."""

    name: str
    lower: float
    upper: float
    velocity: float | None = None
    torque: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("joint name must not be empty")
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise ValueError(f"joint {self.name!r} limits must be finite")
        if self.lower >= self.upper:
            raise ValueError(
                f"joint {self.name!r} lower limit {self.lower} must be < upper limit {self.upper}"
            )
        if self.velocity is not None and (not math.isfinite(self.velocity) or self.velocity <= 0):
            raise ValueError(f"joint {self.name!r} velocity must be > 0")
        if self.torque is not None and (not math.isfinite(self.torque) or self.torque <= 0):
            raise ValueError(f"joint {self.name!r} torque must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "lower": self.lower,
            "upper": self.upper,
            "velocity": self.velocity,
            "torque": self.torque,
        }


@dataclass(frozen=True)
class GripperSpec:
    """A gripper / end-effector degree-of-freedom range."""

    name: str = "gripper"
    dof: int = 1
    lower: float = 0.0
    upper: float = 1.0
    unit: str = "normalized"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("gripper name must not be empty")
        if self.dof < 1:
            raise ValueError("gripper dof must be >= 1")
        if not math.isfinite(self.lower) or not math.isfinite(self.upper) or self.lower >= self.upper:
            raise ValueError(f"gripper {self.name!r} range must satisfy lower < upper")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dof": self.dof,
            "lower": self.lower,
            "upper": self.upper,
            "unit": self.unit,
        }


@dataclass(frozen=True)
class EmbodimentDescription:
    """Serializable description of a robot embodiment."""

    id: str
    joints: tuple[JointSpec, ...] = ()
    grippers: tuple[GripperSpec, ...] = ()
    arm_count: int = 1
    has_mobile_base: bool = False
    action_spaces: tuple[str, ...] = ("joint",)
    camera_roles: tuple[str, ...] = ()
    display_name: str = ""
    home: tuple[float, ...] | None = None
    observation_dim: int | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("embodiment id must not be empty")
        object.__setattr__(self, "joints", tuple(self.joints))
        object.__setattr__(self, "grippers", tuple(self.grippers))
        object.__setattr__(self, "action_spaces", tuple(self.action_spaces))
        object.__setattr__(self, "camera_roles", tuple(self.camera_roles))
        if self.arm_count < 1:
            raise ValueError("arm_count must be >= 1")
        if not self.action_spaces:
            raise ValueError("at least one action_space is required")
        if self.home is not None:
            home = tuple(float(v) for v in self.home)
            if len(home) != len(self.joints):
                raise ValueError(
                    f"embodiment {self.id!r} home has {len(home)} values, expected {len(self.joints)}"
                )
            if not all(math.isfinite(v) for v in home):
                raise ValueError(f"embodiment {self.id!r} home must be finite")
            object.__setattr__(self, "home", home)

    @property
    def joint_count(self) -> int:
        return len(self.joints)

    @property
    def dof(self) -> int:
        """Total actuated DOF: joints plus gripper DOF."""
        return len(self.joints) + sum(g.dof for g in self.grippers)

    @property
    def dual_arm(self) -> bool:
        return self.arm_count > 1

    @property
    def actuators(self) -> tuple[ActuatorSpec, ...]:
        """Actuator layout view: joints followed by gripper DOFs."""
        specs: list[ActuatorSpec] = []
        for joint in self.joints:
            velocity = joint.velocity if joint.velocity is not None else 1.0
            specs.append(
                ActuatorSpec(
                    name=joint.name,
                    kind="joint",
                    lower=float(joint.lower),
                    upper=float(joint.upper),
                    max_velocity=float(velocity),
                    unit="rad",
                )
            )
        for gripper in self.grippers:
            if gripper.dof == 1:
                names = [gripper.name]
            else:
                names = [f"{gripper.name}_{i + 1}" for i in range(gripper.dof)]
            for name in names:
                specs.append(
                    ActuatorSpec(
                        name=name,
                        kind="gripper",
                        lower=float(gripper.lower),
                        upper=float(gripper.upper),
                        max_velocity=1.0,
                        unit=gripper.unit,
                    )
                )
        return tuple(specs)

    @property
    def joint_lower(self) -> tuple[float, ...]:
        return tuple(j.lower for j in self.joints)

    @property
    def joint_upper(self) -> tuple[float, ...]:
        return tuple(j.upper for j in self.joints)

    def supports_action_space(self, action_space: str | None) -> bool:
        if action_space is None:
            return True
        return action_space in self.action_spaces

    def to_capabilities(self) -> dict[str, Any]:
        """JSON-serializable summary for platform capabilities / diagnostics."""
        caps: dict[str, Any] = {
            "id": self.id,
            "display_name": self.display_name or self.id,
            "joint_count": self.joint_count,
            "joints": [joint.to_dict() for joint in self.joints],
            "joint_limits": {
                "lower": list(self.joint_lower),
                "upper": list(self.joint_upper),
            },
            "grippers": [gripper.to_dict() for gripper in self.grippers],
            "arm_count": self.arm_count,
            "dual_arm": self.dual_arm,
            "has_mobile_base": self.has_mobile_base,
            "action_spaces": list(self.action_spaces),
            "camera_roles": list(self.camera_roles),
            "home": list(self.home) if self.home is not None else None,
        }
        if self.observation_dim is not None:
            caps["observation_dim"] = int(self.observation_dim)
        return caps


# -- built-in embodiments -----------------------------------------------------

# Joint limits measured from LiteArm's URDF (assets/litearm_full/urdf/litearm_with_gripper.urdf).
LITEARM_JOINT_SPECS: tuple[JointSpec, ...] = (
    JointSpec("joint1", -2.827, 2.827, velocity=1.0, torque=97.0),
    JointSpec("joint2", -1.745, 1.745, velocity=1.0, torque=97.0),
    JointSpec("joint3", -2.827, 2.827, velocity=1.0, torque=27.0),
    JointSpec("joint4", -3.089, 0.035, velocity=1.0, torque=27.0),
    JointSpec("joint5", -2.827, 2.827, velocity=1.0, torque=12.5),
    JointSpec("joint6", -1.571, 1.571, velocity=1.0, torque=12.5),
    JointSpec("joint7", -1.571, 1.571, velocity=1.0, torque=12.5),
)

LITEARM_GRIPPER = GripperSpec("gripper", dof=1, lower=0.0, upper=0.0425, unit="m")
LITEARM_CAMERA_ROLES = ("overhead", "wrist", "top")

# SO-101 6-DOF follower arm (5 revolute joints + gripper), simulated vendor #2.
SO101_JOINT_SPECS: tuple[JointSpec, ...] = (
    JointSpec("shoulder_pan", -1.9, 1.9, velocity=1.0, torque=20.0),
    JointSpec("shoulder_lift", -1.75, 1.75, velocity=1.0, torque=20.0),
    JointSpec("elbow_flex", -1.7, 1.7, velocity=1.0, torque=16.0),
    JointSpec("wrist_flex", -1.75, 1.75, velocity=1.0, torque=8.0),
    JointSpec("wrist_roll", -2.8, 2.8, velocity=1.0, torque=8.0),
    JointSpec("gripper", 0.0, 1.0, velocity=1.0, torque=5.0),
)
SO101_CAMERA_ROLES = ("wrist", "overhead")


def _apply_runtime_limits(
    joints: Sequence[JointSpec],
    *,
    max_velocity: float | None,
) -> tuple[JointSpec, ...]:
    if max_velocity is None:
        return tuple(joints)
    if not math.isfinite(max_velocity) or max_velocity <= 0:
        raise ValueError(f"max_velocity must be > 0, got {max_velocity}")
    out = []
    for joint in joints:
        velocity = max_velocity if joint.velocity is None else min(joint.velocity, max_velocity)
        out.append(replace(joint, velocity=velocity))
    return tuple(out)


def litearm_pingpong_embodiment(
    *,
    home: Sequence[float] | None = None,
    max_velocity: float | None = None,
) -> EmbodimentDescription:
    """7-DOF LiteArm arm (legacy embodiment id ``litearm-pingpong``)."""
    return EmbodimentDescription(
        id="litearm-pingpong",
        display_name="LiteArm 7-DOF ping-pong arm",
        joints=_apply_runtime_limits(LITEARM_JOINT_SPECS, max_velocity=max_velocity),
        grippers=(LITEARM_GRIPPER,),
        arm_count=1,
        has_mobile_base=False,
        action_spaces=("joint",),
        camera_roles=LITEARM_CAMERA_ROLES,
        home=None if home is None else tuple(home),
    )


def so101_embodiment(
    *,
    home: Sequence[float] | None = None,
    max_velocity: float | None = None,
) -> EmbodimentDescription:
    """Second vendor: 6-DOF SO-101 follower arm (5 arm joints + gripper)."""
    return EmbodimentDescription(
        id="so101",
        display_name="SO-101 6-DOF follower arm",
        joints=_apply_runtime_limits(SO101_JOINT_SPECS, max_velocity=max_velocity),
        grippers=(),
        arm_count=1,
        has_mobile_base=False,
        action_spaces=("joint",),
        camera_roles=SO101_CAMERA_ROLES,
        home=None if home is None else tuple(home),
    )


def generic_embodiment(
    embodiment_id: str = "generic-7dof",
    *,
    joint_count: int = 7,
    home: Sequence[float] | None = None,
    max_velocity: float | None = None,
    grippers: Sequence[GripperSpec] = (),
    arm_count: int = 1,
    has_mobile_base: bool = False,
    action_spaces: Sequence[str] = ("joint",),
    camera_roles: Sequence[str] = (),
) -> EmbodimentDescription:
    """Generic arm description for drivers that do not ship special metadata."""
    if joint_count < 1:
        raise ValueError("joint_count must be >= 1")
    joints = tuple(
        JointSpec(f"joint{i + 1}", -math.pi, math.pi, velocity=max_velocity)
        for i in range(int(joint_count))
    )
    return EmbodimentDescription(
        id=embodiment_id or "generic-7dof",
        joints=joints,
        grippers=tuple(grippers),
        arm_count=arm_count,
        has_mobile_base=has_mobile_base,
        action_spaces=tuple(action_spaces),
        camera_roles=tuple(camera_roles),
        home=None if home is None else tuple(home),
    )


_EMBODIMENTS: dict[str, EmbodimentDescription] = {
    "generic-7dof": generic_embodiment(),
    "fake-7dof": generic_embodiment("fake-7dof"),
    "litearm-pingpong": litearm_pingpong_embodiment(),
    "so101": so101_embodiment(),
}

_ALIASES: dict[str, str] = {
    "litearm": "litearm-pingpong",
    "fake": "fake-7dof",
    "so101-sim": "so101",
}


class UnknownEmbodimentError(KeyError):
    """No description is registered for the requested embodiment id."""


def register_embodiment(description: EmbodimentDescription) -> EmbodimentDescription:
    """Registers (or replaces) an embodiment description by id."""
    if not isinstance(description, EmbodimentDescription):
        raise TypeError("register_embodiment expects an EmbodimentDescription")
    _EMBODIMENTS[description.id] = description
    return description


def unregister_embodiment(embodiment_id: str) -> None:
    """Removes a dynamically registered embodiment (built-ins can be restored)."""
    _EMBODIMENTS.pop(embodiment_id, None)
    if embodiment_id == "litearm-pingpong":
        _EMBODIMENTS["litearm-pingpong"] = litearm_pingpong_embodiment()
    elif embodiment_id == "fake-7dof":
        _EMBODIMENTS["fake-7dof"] = generic_embodiment("fake-7dof")
    elif embodiment_id == "so101":
        _EMBODIMENTS["so101"] = so101_embodiment()
    elif embodiment_id == "generic-7dof":
        _EMBODIMENTS["generic-7dof"] = generic_embodiment()


def builtin_embodiments() -> Mapping[str, EmbodimentDescription]:
    """Snapshot of currently known embodiment descriptions."""
    return dict(_EMBODIMENTS)


def get_embodiment(name: str | None) -> EmbodimentDescription:
    """Returns a registered embodiment; raises ``UnknownEmbodimentError``."""
    key = (name or "").strip()
    key = _ALIASES.get(key, key)
    if key in _EMBODIMENTS:
        return _EMBODIMENTS[key]
    raise UnknownEmbodimentError(f"unknown embodiment {name!r}")


def resolve_embodiment(
    name: str | None,
    *,
    joint_count: int = 7,
    home: Sequence[float] | None = None,
    max_velocity: float | None = None,
) -> EmbodimentDescription:
    """Returns a registered description or a generic one with the requested limits."""
    key = (name or "").strip()
    if not key:
        return generic_embodiment(
            "generic-7dof",
            joint_count=joint_count,
            home=home,
            max_velocity=max_velocity,
        )
    canonical = _ALIASES.get(key, key)
    if canonical == "litearm-pingpong":
        return litearm_pingpong_embodiment(home=home, max_velocity=max_velocity)
    if canonical == "so101":
        return so101_embodiment(home=home, max_velocity=max_velocity)
    if canonical in _EMBODIMENTS:
        base = _EMBODIMENTS[canonical]
        joints = _apply_runtime_limits(base.joints, max_velocity=max_velocity)
        home_values = None
        if home is not None:
            values = tuple(float(v) for v in home)
            if len(values) != len(joints):
                raise ValueError(
                    f"embodiment {canonical!r} home has {len(values)} values, expected {len(joints)}"
                )
            home_values = values
        elif base.home is not None:
            home_values = base.home
        return replace(base, joints=joints, home=home_values)
    return generic_embodiment(
        key,
        joint_count=joint_count,
        home=home,
        max_velocity=max_velocity,
    )
