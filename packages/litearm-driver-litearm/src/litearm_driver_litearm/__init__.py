"""LiteArm hardware driver plugin (real arm only).

The driver runtime and LiteArm model geometry assets are bundled inside this package;
the plugin never resolves a research/workstation project path at runtime. The customer
LiteArm SDK comes from the repo's ``sdk/`` submodules (``make sdk``) and is imported at connect time.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from litearm_station.embodiment import EmbodimentDescription, resolve_embodiment
from litearm_station.drivers.base import (
    ActuatorSpec,
    ArmDriver,
    DriverContext,
    DriverError,
    DriverPluginError,
    RobotDriver,
)


def _import_driver_modules():
    try:
        from . import runtime
    except ImportError as exc:
        raise DriverError(f"failed to import bundled LiteArm driver runtime: {exc}") from exc
    return runtime


class LitearmArmDriver(ArmDriver):
    """Adapter for RealLiteArmDriver (mode=real) and a read-only SDK connection for dry-runs."""

    def __init__(
        self,
        *,
        mode: str = "real",
        port: str | None = None,
        home: list[float] | np.ndarray | None = None,
        max_joint_speed: float = 0.75,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        require_grip: bool = True,
        set_paddle_payload: bool = True,
        project_dir: str | Path | None = None,
        read_only: bool = False,
        realtime: bool = False,
        embodiment: str = "litearm",
        with_gripper: bool = False,
        gripper: dict | None = None,
    ) -> None:
        if mode != "real":
            raise DriverError(
                f"unsupported litearm driver mode: {mode!r}; "
                "this plugin supports mode='real' only (simulation drivers ship in a separate plugin)"
            )
        self.name = "litearm:real"
        self.mode = "real"
        self.embodiment = str(embodiment or "litearm")
        self.port = port
        self.home = None if home is None else np.asarray(home, dtype=float)
        self.max_joint_speed = float(max_joint_speed)
        self.kp_scale = float(kp_scale)
        self.kd_scale = float(kd_scale)
        self.require_grip = bool(require_grip)
        self.set_paddle_payload = bool(set_paddle_payload)
        # Kept for configuration compatibility until the station core drops legacy
        # project_dir; it is never searched or executed.
        self.project_dir = str(project_dir) if project_dir else ""
        self.read_only = bool(read_only)
        self.realtime = bool(realtime)
        self._mod = None
        self._driver = None
        self._sdk_arm = None
        self._opened = False
        self._started_at = time.monotonic()
        self._lock = threading.RLock()
        gripper_cfg = dict(gripper or {})
        if "enabled" in gripper_cfg:
            with_gripper = bool(gripper_cfg["enabled"])
        self.with_gripper = bool(with_gripper)
        self.gripper_cfg = {
            "name": str(gripper_cfg.get("name", "gripper")),
            "lower": float(gripper_cfg.get("lower", 0.0)),
            "upper": float(gripper_cfg.get("upper", 0.0425)),
            "unit": str(gripper_cfg.get("unit", "m")),
            "max_velocity": float(gripper_cfg.get("max_velocity", self.max_joint_speed)),
            "joint": str(gripper_cfg.get("joint", "") or gripper_cfg.get("joint_name", "")),
            "actuator": str(gripper_cfg.get("actuator", "") or gripper_cfg.get("actuator_name", "")),
            "can_channel": str(gripper_cfg.get("can_channel", "can0")),
            "can_id": int(gripper_cfg.get("can_id", 1)),
            "mst_id": int(gripper_cfg.get("mst_id", 0x01)),
            "scale_mm": float(gripper_cfg.get("scale_mm", 42.5)),
            "invert": bool(gripper_cfg.get("invert", False)),
        }
        self._pose_solver = None
        self._kin_arm = None
        self._gripper_backend = None
        self._gripper_pos = float(
            np.clip(gripper_cfg.get("home", 0.0), self.gripper_cfg["lower"], self.gripper_cfg["upper"])
        )
        self._gripper_target = self._gripper_pos

    def describe(self) -> EmbodimentDescription:
        return resolve_embodiment(
            self.embodiment,
            joint_count=7,
            home=self.home,
            max_velocity=self.max_joint_speed,
        )

    def actuation_spec(self) -> tuple[ActuatorSpec, ...]:
        specs = list(super().actuation_spec())
        if self.with_gripper:
            specs.append(
                ActuatorSpec(
                    name=self.gripper_cfg["name"],
                    kind="gripper",
                    lower=self.gripper_cfg["lower"],
                    upper=self.gripper_cfg["upper"],
                    max_velocity=self.gripper_cfg["max_velocity"],
                    unit=self.gripper_cfg["unit"],
                )
            )
        return tuple(specs)

    # -- gripper backend --------------------------------------------------------

    def _init_gripper(self) -> None:
        if not self.with_gripper:
            return
        self._init_real_gripper()

    def _init_real_gripper(self) -> None:
        if self.read_only:
            return
        try:
            from litegrip import LiteGrip  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise DriverError(
                "real gripper support requires the litegrip SDK (run `make sdk` in the litearm-station repo)"
            ) from exc
        try:
            grip = LiteGrip(
                channel=self.gripper_cfg["can_channel"],
                can_id=self.gripper_cfg["can_id"],
                mst_id=self.gripper_cfg["mst_id"],
            )
            self._gripper_backend = grip
            self._gripper_pos = self._read_real_gripper()
        except Exception as exc:  # noqa: BLE001
            raise DriverError(f"failed to open real gripper: {exc}") from exc

    def _read_real_gripper(self) -> float:
        backend = self._gripper_backend
        if backend is None:
            return self._gripper_pos
        try:
            state = backend.get_state(wait=False) if hasattr(backend, "get_state") else None
            if state is None:
                return self._gripper_pos
            if isinstance(state, (int, float)):
                return float(state)
            if hasattr(state, "position_mm"):
                pos_mm = float(state.position_mm)
            elif hasattr(state, "position"):
                pos_mm = float(state.position)
            else:
                return self._gripper_pos
        except Exception:  # noqa: BLE001
            return self._gripper_pos
        scale = max(1e-9, float(self.gripper_cfg["scale_mm"]))
        norm = float(np.clip(pos_mm / scale, 0.0, 1.0))
        if self.gripper_cfg["invert"]:
            norm = 1.0 - norm
        lower, upper = self.gripper_cfg["lower"], self.gripper_cfg["upper"]
        return lower + norm * (upper - lower)

    def _write_real_gripper(self, value: float) -> None:
        backend = self._gripper_backend
        if backend is None:
            return
        lower, upper = self.gripper_cfg["lower"], self.gripper_cfg["upper"]
        norm = float(np.clip((value - lower) / max(1e-9, upper - lower), 0.0, 1.0))
        if self.gripper_cfg["invert"]:
            norm = 1.0 - norm
        pos_mm = norm * float(self.gripper_cfg["scale_mm"])
        try:
            if hasattr(backend, "goto_mm"):
                backend.goto_mm(pos_mm)
            elif hasattr(backend, "goto"):
                backend.goto(pos_mm)
            elif hasattr(backend, "set_position_mm"):
                backend.set_position_mm(pos_mm)
        except Exception as exc:  # noqa: BLE001
            raise DriverError(f"real gripper command failed: {exc}") from exc

    def _load(self):
        if self._mod is None:
            self._mod = _import_driver_modules()
        return self._mod

    def open(self) -> None:
        if self._opened:
            return
        mod = self._load()
        if self.read_only:
            self._open_read_only(mod)
        else:
            motion_check = None
            if self.require_grip:
                try:
                    from ._litegrip_hold import check_grip

                    motion_check = check_grip
                except ImportError:
                    motion_check = None
            self._driver = mod.RealLiteArmDriver(
                port=self.port,
                max_joint_speed=self.max_joint_speed,
                kp_scale=self.kp_scale,
                kd_scale=self.kd_scale,
                park_pose=self.home,
                motion_check=motion_check,
                set_paddle_payload=self.set_paddle_payload,
            )
            self._driver.start()
        self._init_gripper()
        self._opened = True
        self._started_at = time.monotonic()

    def _open_read_only(self, mod) -> None:
        sdk = mod.import_litearm_sdk()
        kwargs = {"move_timeout": 15.0}
        arm = sdk.Arm(**kwargs)
        arm.connect(self.port)
        self._sdk_arm = arm
        self._sdk_state = self._read_sdk_state()
        self._sdk_t = time.monotonic()

    def _read_sdk_state(self):
        msg = self._sdk_arm.get_status_now(timeout=1.0)
        st = msg.value
        if st is None or len(st.q) != 7:
            raise DriverError("failed to read a 7-DOF state frame from LiteArm")
        return np.asarray(st.q, dtype=float), np.asarray(st.dq, dtype=float)

    def close(self) -> None:
        if not self._opened:
            return
        try:
            if self._driver is not None:
                self._driver.shutdown()
            if self._sdk_arm is not None:
                try:
                    self._sdk_arm.close()
                except Exception:
                    pass
        finally:
            self._driver = None
            self._sdk_arm = None
            self._opened = False

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        if self._sdk_arm is not None:
            q, dq = self._read_sdk_state()
            return time.monotonic() - self._started_at, q, dq
        with self._lock:
            if self._driver is None:
                raise DriverError("driver is not open")
            return self._driver.state()

    def command(self, q_target: np.ndarray) -> None:
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to command motors")
        with self._lock:
            if self._driver is None:
                raise DriverError("driver is not open")
            self._driver.command(np.asarray(q_target, dtype=float))

    def read_actuation(self) -> tuple[float, np.ndarray, np.ndarray]:
        if not self.with_gripper:
            return self.state()
        with self._lock:
            t, q, dq = self.state()
            if self._sdk_arm is not None:
                gpos = self._gripper_pos
            else:
                gpos = self._read_real_gripper()
            pos = np.concatenate((np.asarray(q, dtype=np.float64), [float(gpos)]))
            vel = np.concatenate((np.asarray(dq, dtype=np.float64), [0.0]))
            return float(t), pos, vel

    def write_actuation(self, target: np.ndarray, *, now: float | None = None) -> None:
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        spec = self.actuation_spec()
        if arr.shape != (len(spec),):
            raise DriverError(f"target has {arr.size} values, expected {len(spec)}")
        if not np.isfinite(arr).all():
            raise DriverError("target contains non-finite values")
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to command motors")
        self.command(arr[:7])
        if self.with_gripper:
            gval = float(arr[7])
            self._write_real_gripper(gval)
            self._gripper_target = gval

    def ramp_to_actuation(
        self, target: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3
    ) -> None:
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        spec = self.actuation_spec()
        if arr.shape != (len(spec),):
            raise DriverError(f"goal has {arr.size} values, expected {len(spec)}")
        self.ramp_to(arr[:7], max_vel=max_vel, settle_s=settle_s)
        if self.with_gripper:
            gval = float(arr[7])
            self._write_real_gripper(gval)
            self._gripper_target = gval

    def tick(self) -> None:
        with self._lock:
            if self._driver is not None:
                self._driver.tick()
            else:
                time.sleep(0.0)

    def ramp_to(self, q_goal: np.ndarray, max_vel: float = 0.35, settle_s: float = 0.3) -> None:
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to move")
        with self._lock:
            if self._driver is None:
                raise DriverError("driver is not open")
            self._driver.ramp_to(np.asarray(q_goal, dtype=float), max_vel=max_vel, settle_s=settle_s)

    def torque_off(self) -> None:
        if self._sdk_arm is not None:
            try:
                self._sdk_arm.disable()
            except Exception:
                pass
            return
        with self._lock:
            if self._driver is not None and getattr(self._driver, "arm", None) is not None:
                self._driver.arm.disable()

    @property
    def fault_reason(self) -> str | None:
        if self._driver is None:
            return None
        return getattr(self._driver, "fault_reason", None)

    # -- local pose IK capability -------------------------------------------------

    def _pose_arm(self):
        """Return the SDK ``Arm`` whose TCP offset/kinematics state to use.

        Prefers the live hardware session (real or read-only); before the first
        open it falls back to a standalone, unconnected ``Arm`` instance which
        only carries the SDK's local URDF model (zero TCP offset, like the real
        driver).
        """
        if self._driver is not None:
            arm = getattr(self._driver, "arm", None)
            if arm is not None:
                return arm
        if self._sdk_arm is not None:
            return self._sdk_arm
        if self._kin_arm is None:
            from litearm import Arm  # lazy: optional SDK dependency

            self._kin_arm = Arm()
        return self._kin_arm

    def pose_ik_solver(self):
        if self._pose_solver is None:
            from .kinematics import LitearmPoseIKSolver

            joint_count = sum(
                1 for spec in self.actuation_spec() if getattr(spec, "kind", "joint") == "joint"
            )
            self._pose_solver = LitearmPoseIKSolver(self._pose_arm, joint_count=joint_count)
        return self._pose_solver


def _legacy_options(ctx: DriverContext) -> dict:
    cfg = ctx.cfg
    if cfg is None:
        return {}
    _, arm = cfg.primary_arm()
    return {
        "mode": cfg.driver.mode,
        "port": arm.port or None,
        "home": list(arm.home),
        "max_joint_speed": cfg.station.max_speed,
        "kp_scale": arm.kp_scale,
        "kd_scale": arm.kd_scale,
        "require_grip": arm.require_grip,
        "set_paddle_payload": arm.set_paddle_payload,
        "realtime": cfg.driver.realtime,
        "embodiment": cfg.robot.embodiment,
    }


_ALLOWED_OPTIONS = {
    "mode",
    "port",
    "home",
    "max_joint_speed",
    "kp_scale",
    "kd_scale",
    "require_grip",
    "set_paddle_payload",
    "project_dir",
    "read_only",
    "realtime",
    "embodiment",
    "with_gripper",
    "gripper",
}


def create(ctx: DriverContext) -> RobotDriver:
    """Entry point factory for the ``litearm`` real-arm driver plugin."""
    unknown = sorted(set(ctx.options) - _ALLOWED_OPTIONS)
    if unknown:
        raise DriverPluginError(
            f"unknown option(s) for driver plugin {ctx.plugin!r}: {', '.join(unknown)}"
        )
    options = _legacy_options(ctx)
    options.update(dict(ctx.options))
    options["read_only"] = ctx.read_only
    options.setdefault("max_joint_speed", ctx.max_joint_speed)
    return LitearmArmDriver(**options)


__all__ = ["LitearmArmDriver", "create"]
