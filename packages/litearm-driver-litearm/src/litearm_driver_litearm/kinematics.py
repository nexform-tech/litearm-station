"""LiteArm SDK local FK/IK adapter for station pose point-to-point motion.

This wraps ``litearm.kinematics.Kinematics`` (local Pinocchio model shipped
inside the SDK) behind the station's ``PoseIKSolver`` protocol.  It only
computes FK/IK locally and never calls ``arm.move_pose()`` / ``arm.movej_sync()``
or sends any firmware command: the station controller executes the resulting
joint target through the driver's own ramped actuation path.

``pinocchio`` / the SDK robotics extra is optional: importing or constructing
the local model lazily raises :class:`PoseIKError` with reason ``unavailable``
so the station keeps starting and ``move_joint`` keeps working without it.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from litearm_station.station.kinematics import PoseIKError, PoseIKResult

_FRAMES = ("tool", "flange")
_DEFAULT_FRAME = "tool"

# SDK LocalKinematicsError reasons -> station reason codes.
_SDK_REASON_MAP = {
    "joint_limit": "limit",
    "no_solution": "no_solution",
    "near_singular": "near_singular",
    "branch_jump": "branch_jump",
    "invalid_limits": "limit",
}


def _unavailable(exc: BaseException) -> PoseIKError:
    return PoseIKError(
        "unavailable",
        "本地位姿 IK 不可用（需要 Pinocchio/litearm-python[robotics]）: "
        f"{exc}",
    )


class LitearmPoseIKSolver:
    """``PoseIKSolver`` backed by the LiteArm SDK's local kinematics model."""

    frames: tuple[str, ...] = _FRAMES
    default_frame: str = _DEFAULT_FRAME

    def __init__(self, arm_provider: Callable[[], Any], *, joint_count: int) -> None:
        self._arm_provider = arm_provider
        self.joint_count = int(joint_count)

    # -- helpers -----------------------------------------------------------------

    def _frame(self, frame: str | None) -> str:
        value = str(frame if frame is not None else self.default_frame).strip().lower()
        if value not in self.frames:
            raise PoseIKError(
                "invalid_pose",
                f"unsupported frame {frame!r}; expected one of {list(self.frames)}",
            )
        return value

    def _kinematics(self):
        try:
            arm = self._arm_provider()
            return arm.kinematics
        except PoseIKError:
            raise
        except (ImportError, OSError) as exc:
            raise _unavailable(exc) from exc

    def _joints(self, values: Sequence[float], label: str) -> list[float]:
        if isinstance(values, (str, bytes)):
            raise PoseIKError("invalid_pose", f"{label} must be a sequence of joint angles")
        try:
            out = [float(v) for v in values]
        except (TypeError, ValueError) as exc:
            raise PoseIKError("invalid_pose", f"{label} contains non-numeric values") from exc
        if len(out) != self.joint_count:
            raise PoseIKError(
                "dimension_mismatch",
                f"{label} has {len(out)} joints, driver has {self.joint_count}",
            )
        return out

    # -- capability --------------------------------------------------------------

    def available(self) -> tuple[bool, str]:
        """Probe whether the local kinematics model (Pinocchio + URDF) can load."""
        try:
            kin = self._kinematics()
            _ = kin.model  # constructs RobotModel -> imports pinocchio + URDF
            return True, ""
        except PoseIKError as exc:
            return False, exc.message
        except Exception as exc:  # noqa: BLE001 - availability probe never raises
            return False, str(exc) or exc.__class__.__name__

    # -- PoseIKSolver ------------------------------------------------------------

    def solve(
        self,
        pose: Sequence[float],
        q_seed: Sequence[float],
        frame: str | None = None,
    ) -> PoseIKResult:
        use_frame = self._frame(frame)
        seed = self._joints(q_seed, "q_seed")
        try:
            from litearm.errors import IKError, InvalidCommandError
            from litearm.kinematics import LocalKinematicsError
        except (ImportError, OSError) as exc:
            raise _unavailable(exc) from exc
        try:
            kin = self._kinematics()
            # Always pass an explicit q_seed: the SDK then uses the URDF model limits
            # and never reads hardware state or live joint parameters.
            sol = kin.ik(pose, q_seed=seed, frame=use_frame)
        except PoseIKError:
            raise
        except LocalKinematicsError as exc:
            sdk_reason = str(getattr(exc, "reason", "") or "no_solution")
            details: dict[str, Any] = {"sdk_reason": sdk_reason}
            sigma = getattr(exc, "sigma_min", None)
            if sigma is not None:
                details["sigma_min"] = float(sigma)
            delta = getattr(exc, "max_joint_delta", None)
            if delta is not None:
                details["max_joint_delta"] = float(delta)
            raise PoseIKError(
                _SDK_REASON_MAP.get(sdk_reason, sdk_reason),
                str(exc) or sdk_reason,
                details,
            ) from exc
        except InvalidCommandError as exc:
            raise PoseIKError("invalid_pose", str(exc)) from exc
        except IKError as exc:
            raise PoseIKError("no_solution", str(exc)) from exc
        except (ImportError, OSError) as exc:
            raise _unavailable(exc) from exc
        except (TypeError, ValueError) as exc:
            raise PoseIKError("invalid_pose", f"invalid pose: {exc}") from exc
        q = tuple(float(v) for v in sol.q)
        if len(q) != self.joint_count:
            raise PoseIKError(
                "dimension_mismatch",
                f"IK returned {len(q)} joints, driver has {self.joint_count}",
            )
        return PoseIKResult(
            q=q,
            position_error_m=float(sol.position_error),
            orientation_error_rad=float(sol.orientation_error),
            sigma_min=float(sol.sigma_min),
            frame=use_frame,
            solver_info={
                "iterations": int(getattr(sol, "iterations", 0)),
                "max_joint_delta": float(getattr(sol, "max_joint_delta", 0.0)),
                "failure": str(getattr(sol, "failure", "none")),
            },
        )

    def fk(self, q: Sequence[float], frame: str | None = None) -> tuple[float, ...]:
        use_frame = self._frame(frame)
        values = self._joints(q, "q")
        try:
            from litearm.errors import InvalidCommandError
        except (ImportError, OSError) as exc:
            raise _unavailable(exc) from exc
        try:
            kin = self._kinematics()
            pose = kin.fk(values, frame=use_frame)
        except PoseIKError:
            raise
        except InvalidCommandError as exc:
            raise PoseIKError("invalid_pose", str(exc)) from exc
        except (ImportError, OSError) as exc:
            raise _unavailable(exc) from exc
        except (TypeError, ValueError) as exc:
            raise PoseIKError("invalid_pose", f"invalid joint vector: {exc}") from exc
        out = tuple(float(v) for v in pose)
        if len(out) < 6:
            raise PoseIKError("invalid_pose", f"FK returned {len(out)} values, expected 6")
        return out[:6]


def as_public_dict(result: PoseIKResult) -> Mapping[str, Any]:
    """Small JSON-friendly view of an IK result (used in logs/results)."""
    return {
        "position_error_m": result.position_error_m,
        "orientation_error_rad": result.orientation_error_rad,
        "sigma_min": result.sigma_min,
        "frame": result.frame,
        "solver_info": dict(result.solver_info or {}),
    }


__all__ = ["LitearmPoseIKSolver", "as_public_dict"]
