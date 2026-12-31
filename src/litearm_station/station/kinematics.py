"""Optional pose IK capability interface for drivers.

The station core never imports a specific robot SDK or kinematics library:
drivers that can solve Cartesian pose targets expose an implementation of
:class:`PoseIKSolver` through ``RobotDriver.pose_ik_solver()``.  Everything
here depends only on the standard library so the core stays lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class PoseIKResult:
    """Joint solution for one Cartesian pose target."""

    q: tuple[float, ...]
    position_error_m: float
    orientation_error_rad: float
    sigma_min: float
    frame: str = "tool"
    solver_info: Mapping[str, Any] = field(default_factory=dict)


class PoseIKError(Exception):
    """Structured pose IK failure.

    ``reason`` is a short machine-readable code, for example ``unavailable``,
    ``no_solution``, ``near_singular``, ``branch_jump``, ``limit``,
    ``invalid_pose`` or ``dimension_mismatch``.  ``details`` carries optional
    diagnostics such as SDK failure reasons, residuals or singular values.
    """

    def __init__(
        self,
        reason: str,
        message: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = str(reason or "no_solution")
        self.message = str(message or self.reason)
        self.details = dict(details or {})


@runtime_checkable
class PoseIKSolver(Protocol):
    """Drivers implement this protocol to provide local pose FK/IK."""

    frames: tuple[str, ...]
    default_frame: str

    def solve(
        self,
        pose: Sequence[float],
        q_seed: Sequence[float],
        frame: str | None = None,
    ) -> PoseIKResult:
        """Solve IK for ``pose`` seeded at ``q_seed`` (joint radians).

        Raises :class:`PoseIKError` on failure.
        """
        ...

    def fk(self, q: Sequence[float], frame: str | None = None) -> tuple[float, ...]:
        """Return the end-effector pose ``(x, y, z, roll, pitch, yaw)`` for ``q``."""
        ...


__all__ = ["PoseIKError", "PoseIKResult", "PoseIKSolver"]
