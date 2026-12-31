"""Client-side EEF action adaptation (FK/IK via the driver's ``PoseIKSolver``).

Models trained with an EEF head output end-effector poses; the station adds
``state.<prefix>_eef_xyz`` / ``state.<prefix>_eef_rot6`` from measured joints
through local FK and solves the returned pose rows to joint targets through the
driver's local IK (``move_pose`` uses the same solver).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .kinematics import PoseIKError
from .safety import SafetyError

_ROT_WIDTH = {"rot6": 6, "rotvec": 3, "quat": 4, "rpy": 3}


class EefActionError(ValueError):
    """EEF action cannot be parsed or solved."""


# -- rotation conversions ----------------------------------------------------------


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_rpy(matrix: np.ndarray) -> tuple[float, float, float]:
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    sp = -m[2, 0]
    sp = max(-1.0, min(1.0, float(sp)))
    pitch = math.asin(sp)
    if abs(math.cos(pitch)) < 1e-9:
        roll = 0.0
        yaw = math.atan2(-m[0, 1], m[1, 1])
    else:
        roll = math.atan2(m[2, 1], m[2, 2])
        yaw = math.atan2(m[1, 0], m[0, 0])
    return (roll, pitch, yaw)


def rpy_to_rot6(rpy: Sequence[float]) -> np.ndarray:
    m = rpy_to_matrix(rpy)
    return np.array([m[0, 0], m[1, 0], m[2, 0], m[0, 1], m[1, 1], m[2, 1]], dtype=np.float64)


def rot6_to_matrix(rot6: Sequence[float]) -> np.ndarray:
    v = np.asarray(rot6, dtype=np.float64).reshape(6)
    a = v[:3]
    b = v[3:6]
    na = float(np.linalg.norm(a))
    if na < 1e-9:
        raise EefActionError("6D rotation first vector has zero length")
    a = a / na
    b = b - float(np.dot(a, b)) * a
    nb = float(np.linalg.norm(b))
    if nb < 1e-9:
        raise EefActionError("6D rotation vectors are parallel")
    b = b / nb
    c = np.cross(a, b)
    return np.column_stack([a, b, c])


def rotvec_to_matrix(rotvec: Sequence[float]) -> np.ndarray:
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    axis = v / angle
    kx, ky, kz = axis
    k = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def quat_to_matrix(quat: Sequence[float], *, order: str = "wxyz") -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    if order == "xyzw":
        x, y, z, w = q
    else:
        w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        raise EefActionError("quaternion has zero norm")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def orientation_to_rpy(values: Sequence[float], rotation: str) -> tuple[float, float, float]:
    if rotation == "rot6":
        return matrix_to_rpy(rot6_to_matrix(values))
    if rotation == "rotvec":
        return matrix_to_rpy(rotvec_to_matrix(values))
    if rotation == "quat":
        return matrix_to_rpy(quat_to_matrix(values))
    if rotation == "rpy":
        arr = np.asarray(values, dtype=np.float64).reshape(3)
        return (float(arr[0]), float(arr[1]), float(arr[2]))
    raise EefActionError(f"unknown rotation convention {rotation!r}")


# -- action part parsing -----------------------------------------------------------


def parse_eef_action_parts(
    action_spans: Sequence[tuple[str, int, int]],
    *,
    rotation: str = "rot6",
) -> dict[str, Any]:
    """Finds the EEF parts in a contract's action spans and their column slices."""
    xyz: tuple[str, int, int] | None = None
    orient: tuple[str, int, int] | None = None
    grip: tuple[str, int, int] | None = None
    arm_head: tuple[str, int, int] | None = None
    prefix = ""
    for name, start, end in action_spans:
        width = end - start
        if name == "eef_xyz" or name.endswith("_eef_xyz"):
            if width != 3:
                raise EefActionError(f"EEF position part {name!r} must be width 3, got {width}")
            xyz = (name, start, end)
            prefix = name[: -len("eef_xyz")].rstrip("_")
        elif name == "eef_rot6" or name.endswith("_eef_rot6"):
            if width != 6:
                raise EefActionError(f"EEF rotation part {name!r} must be width 6, got {width}")
            orient = (name, start, end)
            prefix = prefix or name[: -len("eef_rot6")].rstrip("_")
        elif any(name == f"eef_{k}" or name.endswith(f"_eef_{k}") for k in ("rotvec", "quat", "rpy")):
            suf = next(k for k in ("rotvec", "quat", "rpy") if name.endswith(f"eef_{k}"))
            expected = _ROT_WIDTH[suf]
            if width != expected:
                raise EefActionError(f"EEF rotation part {name!r} must be width {expected}, got {width}")
            orient = (name, start, end)
            rotation = suf
            prefix = prefix or name[: -(len(suf) + 4)].rstrip("_")
        elif name in ("grip", "gripper") or name.endswith("_grip") or name.endswith("_gripper"):
            if width != 1:
                raise EefActionError(f"EEF gripper part {name!r} must be width 1, got {width}")
            grip = (name, start, end)
        elif name == "arm" or name.endswith("_arm"):
            arm_head = (name, start, end)
    if xyz is None:
        raise EefActionError(
            "EEF action contract needs a position part (action.<prefix>_eef_xyz, width 3)"
        )
    if orient is None:
        raise EefActionError(
            f"EEF action contract needs an orientation part (action.<prefix>_eef_{rotation}, "
            f"width {_ROT_WIDTH[rotation]})"
        )
    return {
        "prefix": prefix,
        "xyz": xyz,
        "orientation": orient,
        "grip": grip,
        "arm": arm_head,
        "rotation": rotation,
    }


class EefToJointMap:
    """Maps EEF action rows to actuator-space joint+gripper rows via local IK."""

    native = True

    def __init__(
        self,
        solver: Any,
        actuation_spec: Sequence[Any],
        *,
        action_spans: Sequence[tuple[str, int, int]] | None = None,
        eef_cfg: Mapping[str, Any] | None = None,
        ready: Sequence[float] | np.ndarray | None = None,
        q_getter=None,
    ) -> None:
        if solver is None:
            raise EefActionError("EEF action space needs a driver PoseIKSolver (pose_ik_solver())")
        self.solver = solver
        self.actuation = tuple(actuation_spec)
        self.cfg = dict(eef_cfg or {})
        rotation = str(self.cfg.get("rotation", "rot6"))
        if rotation not in _ROT_WIDTH:
            raise EefActionError(f"policy.eef.rotation must be one of {tuple(_ROT_WIDTH)}, got {rotation!r}")
        self.rotation = rotation
        self.absolute = bool(self.cfg.get("absolute", True))
        self.delta_rotation = str(self.cfg.get("delta_rotation", "base"))
        tcp = self.cfg.get("tcp") if isinstance(self.cfg.get("tcp"), Mapping) else {}
        self.tcp_xyz = [float(v) for v in (tcp.get("xyz") or [0.0, 0.0, 0.0])]
        self.tcp_rpy = [float(v) for v in (tcp.get("rpy") or [0.0, 0.0, 0.0])]
        ik = self.cfg.get("ik") if isinstance(self.cfg.get("ik"), Mapping) else {}
        self.max_joint_delta = float(ik.get("max_joint_delta", 0.35)) if ik.get("max_joint_delta", 0.35) is not None else None
        self.on_failure = str(ik.get("on_failure", "stop"))
        if self.on_failure not in ("stop", "hold"):
            raise EefActionError("policy.eef.ik.on_failure must be stop or hold")
        self.joint_indices = [i for i, a in enumerate(self.actuation) if getattr(a, "kind", "joint") == "joint"]
        self.gripper_indices = [i for i, a in enumerate(self.actuation) if getattr(a, "kind", "joint") != "joint"]
        self.joint_names = [str(getattr(self.actuation[i], "name", f"joint{i}")) for i in self.joint_indices]
        self.joint_limits = np.asarray(
            [
                [float(getattr(self.actuation[i], "lower", -math.pi)), float(getattr(self.actuation[i], "upper", math.pi))]
                for i in self.joint_indices
            ],
            dtype=np.float64,
        )
        self.frame = str(self.cfg.get("frame", getattr(solver, "default_frame", "tool") or "tool"))
        frames = tuple(str(f) for f in (getattr(solver, "frames", ()) or ()))
        if frames:
            match = next((f for f in frames if f.lower() == self.frame.lower()), None)
            if match is None:
                raise EefActionError(f"unsupported EEF frame {self.frame!r}; supported: {list(frames)}")
            self.frame = match
        self.q_getter = q_getter
        self.ready = (
            np.asarray(ready, dtype=np.float64).reshape(-1)
            if ready is not None
            else np.zeros(len(self.actuation), dtype=np.float64)
        )
        self._last_q: np.ndarray | None = None
        self._last_row: np.ndarray | None = None
        self.parts: dict[str, Any] | None = None
        self.prefix = ""
        self.raw_width = 0
        self.rotation = rotation
        if action_spans is not None:
            self.configure(action_spans)

    def configure(self, action_spans: Sequence[tuple[str, int, int]]) -> None:
        rotation = self.rotation
        self.parts = parse_eef_action_parts(action_spans, rotation=rotation)
        self.rotation = self.parts["rotation"]
        self.prefix = self.parts["prefix"]
        self.raw_width = max(end for _n, _s, end in action_spans)
        self._last_q = None
        self._last_row = None

    # -- state provider ------------------------------------------------------------

    def state_part_widths(self) -> dict[str, int]:
        p = f"{self.prefix}_" if self.prefix else ""
        return {f"{p}eef_xyz": 3, f"{p}eef_rot6": 6}

    def state_values(self, q: Sequence[float]) -> dict[str, np.ndarray]:
        pose = np.asarray(self.solver.fk(q, frame=self.frame), dtype=np.float64).reshape(-1)
        if pose.size < 6 or not np.isfinite(pose[:6]).all():
            raise EefActionError(f"FK returned an invalid pose: {pose!r}")
        p = f"{self.prefix}_" if self.prefix else ""
        if self._has_tcp_offset():
            pose = np.asarray(self._frame_pose_to_tcp(pose[:6]), dtype=np.float64)
        xyz = pose[:3].astype(np.float64)
        rot6 = rpy_to_rot6(pose[3:6])
        return {f"{p}eef_xyz": xyz, f"{p}eef_rot6": rot6}

    def _has_tcp_offset(self) -> bool:
        return any(abs(v) > 1e-12 for v in (*self.tcp_xyz, *self.tcp_rpy))

    def _frame_pose_to_tcp(self, pose: Sequence[float]) -> list[float]:
        p = np.asarray(pose, dtype=np.float64).reshape(-1)
        pos = p[:3]
        r_frame = rpy_to_matrix(p[3:6])
        offset = np.asarray(self.tcp_xyz, dtype=np.float64)
        tcp_pos = pos + r_frame @ offset
        tcp_rot = r_frame @ rpy_to_matrix(self.tcp_rpy)
        tcp_rpy = matrix_to_rpy(tcp_rot)
        return [float(tcp_pos[0]), float(tcp_pos[1]), float(tcp_pos[2]),
                float(tcp_rpy[0]), float(tcp_rpy[1]), float(tcp_rpy[2])]

    def _tcp_pose_to_frame(self, pose: Sequence[float]) -> list[float]:
        p = np.asarray(pose, dtype=np.float64).reshape(-1)
        tcp_pos = p[:3]
        r_tcp = rpy_to_matrix(p[3:6])
        offset = np.asarray(self.tcp_xyz, dtype=np.float64)
        r_frame = r_tcp @ rpy_to_matrix(self.tcp_rpy).T
        frame_pos = tcp_pos - r_frame @ offset
        frame_rpy = matrix_to_rpy(r_frame)
        return [float(frame_pos[0]), float(frame_pos[1]), float(frame_pos[2]),
                float(frame_rpy[0]), float(frame_rpy[1]), float(frame_rpy[2])]

    # -- solving -------------------------------------------------------------------

    def reset(self) -> None:
        self._last_q = None
        self._last_row = None

    def _seed_q(self, q_seed: Sequence[float] | None) -> np.ndarray:
        if q_seed is not None:
            arr = np.asarray(q_seed, dtype=np.float64).reshape(-1)
            if arr.size >= len(self.joint_indices):
                return arr[: len(self.joint_indices)].copy()
        if self._last_q is not None:
            return self._last_q.copy()
        if self.q_getter is not None:
            try:
                arr = np.asarray(self.q_getter(), dtype=np.float64).reshape(-1)
                if arr.size >= len(self.joint_indices) and np.isfinite(arr[: len(self.joint_indices)]).all():
                    return arr[: len(self.joint_indices)].copy()
            except Exception:  # noqa: BLE001
                pass
        return self.ready[self.joint_indices].copy()

    def _parse_row(self, raw: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float, float] | None, float | None]:
        if self.parts is None:
            raise EefActionError("EefToJointMap is not configured with action spans")
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if arr.size < self.raw_width or not np.isfinite(arr).all():
            raise EefActionError(
                f"EEF action row has width {arr.size}, expected at least {self.raw_width} finite"
            )
        xyz = arr[self.parts["xyz"][1]: self.parts["xyz"][2]]
        _, os_, oe = self.parts["orientation"]
        ori = arr[os_:oe]
        rpy = orientation_to_rpy(ori, self.rotation)
        grip_val = None
        if self.parts["grip"] is not None:
            _, gs, ge = self.parts["grip"]
            grip_val = float(arr[gs])
        return xyz, grip_val, rpy, grip_val

    def _fail(self, reason: str, message: str) -> np.ndarray:
        if self.on_failure == "hold":
            if self._last_row is not None:
                return self._last_row.copy()
            row = self.ready.copy()
            return row
        from ..policy_client import PolicyFatal

        raise PolicyFatal(f"EEF IK failed ({reason}): {message}")

    def solve_row(self, raw: np.ndarray, q_seed: Sequence[float] | None = None) -> np.ndarray:
        xyz, _g, rpy, grip_val = self._parse_row(raw)
        seed = self._seed_q(q_seed)
        q_prev = seed
        try:
            if self.absolute:
                pose = [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(rpy[0]), float(rpy[1]), float(rpy[2])]
                if self._has_tcp_offset():
                    pose = self._tcp_pose_to_frame(pose)
            else:
                current = np.asarray(self.solver.fk(q_prev, frame=self.frame), dtype=np.float64).reshape(-1)
                if current.size < 6 or not np.isfinite(current[:6]).all():
                    raise PoseIKError("no_solution", "FK returned an invalid pose")
                if self._has_tcp_offset():
                    current = np.asarray(self._frame_pose_to_tcp(current[:6]), dtype=np.float64)
                r_fk = rpy_to_matrix(current[3:6])
                r_delta = rpy_to_matrix(rpy)
                if self.delta_rotation == "tool":
                    pos = current[:3] + r_fk @ xyz
                    r_new = r_fk @ r_delta
                else:
                    pos = current[:3] + xyz
                    r_new = r_delta @ r_fk
                rpy_new = matrix_to_rpy(r_new)
                pose = [float(pos[0]), float(pos[1]), float(pos[2]), float(rpy_new[0]), float(rpy_new[1]), float(rpy_new[2])]
                if self._has_tcp_offset():
                    pose = self._tcp_pose_to_frame(pose)
            result = self.solver.solve(pose, q_prev, frame=self.frame)
        except PoseIKError as exc:
            return self._fail(exc.reason, exc.message)
        except EefActionError:
            raise
        except Exception as exc:  # noqa: BLE001
            return self._fail("no_solution", f"{type(exc).__name__}: {exc}")
        q = np.asarray(getattr(result, "q", ()), dtype=np.float64).reshape(-1)
        if q.shape != (len(self.joint_indices),) or not np.isfinite(q).all():
            return self._fail(
                "no_solution",
                f"IK returned invalid joints (expected {len(self.joint_indices)} finite, got {q.tolist()})",
            )
        if np.any(q < self.joint_limits[:, 0] - 1e-9) or np.any(q > self.joint_limits[:, 1] + 1e-9):
            return self._fail("limit", f"IK joint target outside limits: {q.tolist()}")
        if self.max_joint_delta is not None:
            delta = float(np.max(np.abs(q - q_prev))) if q.size else 0.0
            if delta > self.max_joint_delta + 1e-9:
                return self._fail(
                    "branch_jump",
                    f"IK joint jump {delta:.4f} rad exceeds max_joint_delta {self.max_joint_delta:.4f}",
                )
        row = self._last_row.copy() if self._last_row is not None else self.ready.copy()
        if row.shape != (len(self.actuation),):
            row = np.zeros(len(self.actuation), dtype=np.float64)
        row[self.joint_indices] = q
        if grip_val is not None and self.gripper_indices:
            for gi in self.gripper_indices:
                spec = self.actuation[gi]
                row[gi] = float(np.clip(grip_val, float(getattr(spec, "lower", 0.0)), float(getattr(spec, "upper", 1.0))))
        elif self.gripper_indices:
            for gi in self.gripper_indices:
                row[gi] = float(self.ready[gi])
        self._last_q = q.copy()
        self._last_row = row.copy()
        return row

    def solve_chunk(self, rows: np.ndarray, q_seed: Sequence[float] | None = None) -> np.ndarray:
        arr = np.asarray(rows, dtype=np.float64)
        if arr.ndim == 1:
            return self.solve_row(arr, q_seed)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise EefActionError(f"EEF action chunk has invalid shape {arr.shape}")
        out = np.zeros((arr.shape[0], len(self.actuation)), dtype=np.float64)
        seed = self._seed_q(q_seed)
        for i, row in enumerate(arr):
            solved = self.solve_row(row, seed)
            out[i] = solved
            seed = solved[self.joint_indices]
        return out

    def __call__(self, raw: np.ndarray, obs: np.ndarray | None = None) -> np.ndarray:
        del obs
        return self.solve_row(raw, None)


class EefStateProvider:
    """Supplies ``state.<prefix>_eef_xyz/rot6`` from measured joints via FK."""

    name = "eef"

    def __init__(self, driver: Any, mapper: EefToJointMap) -> None:
        self.driver = driver
        self.mapper = mapper

    def parts(self) -> dict[str, int]:
        return dict(self.mapper.state_part_widths())

    def capabilities(self) -> list[str]:
        return ["eef_state"]

    def read(self, parts: Mapping[str, int], *, now: float) -> dict[str, np.ndarray]:
        del now
        from ..drivers.base import DriverError

        try:
            if hasattr(self.driver, "read_actuation"):
                _, pos, _ = self.driver.read_actuation()
            else:
                _, pos, _ = self.driver.state()
        except Exception as exc:  # noqa: BLE001
            raise DriverError(f"eef state read failed: {exc}") from exc
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
        q = pos_arr[self.mapper.joint_indices]
        values = self.mapper.state_values(q)
        return {name: values[name] for name in parts if name in values}

    def close(self) -> None:
        return None


__all__ = [
    "EefActionError",
    "EefStateProvider",
    "EefToJointMap",
    "matrix_to_rpy",
    "orientation_to_rpy",
    "parse_eef_action_parts",
    "quat_to_matrix",
    "rot6_to_matrix",
    "rotvec_to_matrix",
    "rpy_to_matrix",
    "rpy_to_rot6",
]
