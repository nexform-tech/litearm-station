"""LiteArm MuJoCo simulation driver plugin (development/demo only).

Provides the statically registered ``mujoco`` driver and camera type, bundled scene assets, and an optional
local observation state source (simulated ball truth). It never drives real hardware; the
real-arm driver lives in the separate ``litearm-driver-litearm`` package.
"""

from __future__ import annotations

import os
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
        from litearm_driver_litearm.geometry.paddle import READY_CENTER

        from . import runtime
    except ImportError as exc:
        raise DriverError(f"failed to import bundled LiteArm simulation runtime: {exc}") from exc
    return runtime, READY_CENTER


def _parse_ball_state(raw) -> dict:
    if raw is None or raw is False:
        return {"enabled": False}
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise DriverError("ball_state must be a boolean or an object")
    cfg = {
        "enabled": bool(raw.get("enabled", True)),
        "ready_center": [0.44, 0.0, 0.36],
        "drop_height_m": 0.25,
        "drop_velocity": [0.0, 0.0, 0.0],
    }
    if raw.get("ready_center") is not None:
        center = np.asarray(raw["ready_center"], dtype=float).reshape(-1)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise DriverError("ball_state.ready_center must be 3 finite numbers")
        cfg["ready_center"] = center.tolist()
    if raw.get("drop_height_m") is not None:
        height = float(raw["drop_height_m"])
        if not np.isfinite(height) or height < 0:
            raise DriverError("ball_state.drop_height_m must be a non-negative number")
        cfg["drop_height_m"] = height
    if raw.get("drop_velocity") is not None:
        vel = np.asarray(raw["drop_velocity"], dtype=float).reshape(-1)
        if vel.shape != (3,) or not np.isfinite(vel).all():
            raise DriverError("ball_state.drop_velocity must be 3 finite numbers")
        cfg["drop_velocity"] = vel.tolist()
    return cfg


class LitearmMujocoArmDriver(ArmDriver):
    """Simulation adapter for LiteArmMujocoDriver with optional gripper and local ball state."""

    def __init__(
        self,
        *,
        mode: str = "mujoco",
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
        ball_state: bool | dict = False,
    ) -> None:
        if mode != "mujoco":
            raise DriverError(
                f"unsupported simulation driver mode: {mode!r}; this plugin supports mode='mujoco' only"
            )
        self.name = "mujoco:litearm"
        self.mode = "mujoco"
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
        self.ball_cfg = _parse_ball_state(ball_state)
        self.provide_ball_state = bool(self.ball_cfg.get("enabled"))
        self.read_only = bool(read_only)
        self.realtime = bool(realtime)
        self._mod = None
        self._driver = None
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
        }
        self._gripper_joint_id: int | None = None
        self._gripper_actuator_id: int | None = None
        self._gripper_qpos_adr: int | None = None
        self._gripper_dof_adr: int | None = None
        self._gripper_ctrl_adr: int | None = None
        self._gripper_pos = float(
            np.clip(gripper_cfg.get("home", 0.0), self.gripper_cfg["lower"], self.gripper_cfg["upper"])
        )
        self._gripper_target = self._gripper_pos
        self._gripper_vel = 0.0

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
        driver = self._driver
        model = getattr(driver, "m", None)
        if model is None:
            raise DriverError("gripper requires an open MuJoCo scene")
        import mujoco  # type: ignore

        joint_name = self.gripper_cfg["joint"] or self.gripper_cfg["name"]
        actuator_name = self.gripper_cfg["actuator"] or joint_name
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            # look for the first gripper-like joint
            for j in range(model.njnt):
                try:
                    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                except Exception:
                    name = ""
                if "grip" in name.lower():
                    jid = j
                    break
        if jid < 0:
            raise DriverError(
                f"gripper joint {joint_name!r} not found in MuJoCo scene; "
                "set driver.config.gripper.joint"
            )
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
        if aid < 0 and getattr(model, "nu", 0) > 0:
            for a in range(model.nu):
                try:
                    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or ""
                except Exception:
                    name = ""
                if "grip" in name.lower():
                    aid = a
                    break
        self._gripper_joint_id = int(jid)
        self._gripper_qpos_adr = int(model.jnt_qposadr[jid])
        self._gripper_dof_adr = int(model.jnt_dofadr[jid])
        self._gripper_actuator_id = int(aid) if aid >= 0 else None
        if aid >= 0 and hasattr(model, "actuator_trnid"):
            self._gripper_ctrl_adr = int(aid)
        lo, hi = model.jnt_range[jid]
        if hi > lo:
            self.gripper_cfg["lower"] = float(lo)
            self.gripper_cfg["upper"] = float(hi)
        data = getattr(driver, "d", None)
        if data is not None:
            self._gripper_pos = float(np.clip(data.qpos[self._gripper_qpos_adr], lo, hi))

    def _read_mujoco_gripper(self) -> float:
        driver = self._driver
        data = getattr(driver, "d", None) if driver is not None else None
        if data is None or self._gripper_qpos_adr is None:
            return self._gripper_pos
        pos = float(data.qpos[self._gripper_qpos_adr])
        vel = float(data.qvel[self._gripper_dof_adr]) if self._gripper_dof_adr is not None else 0.0
        self._gripper_vel = vel
        self._gripper_pos = pos
        return pos

    def _write_mujoco_gripper(self, value: float) -> None:
        driver = self._driver
        if driver is None:
            return
        if self._gripper_actuator_id is not None and hasattr(driver, "d"):
            try:
                driver.d.ctrl[self._gripper_actuator_id] = float(value)
            except Exception:  # noqa: BLE001
                pass
        elif hasattr(driver, "d") and self._gripper_qpos_adr is not None:
            try:
                driver.d.qpos[self._gripper_qpos_adr] = float(value)
            except Exception:  # noqa: BLE001
                pass
        self._gripper_target = float(value)

    def _load(self):
        if self._mod is None:
            self._mod, _ = _import_driver_modules()
        return self._mod

    def open(self) -> None:
        if self._opened:
            return
        # Headless servers need an offscreen GL backend before MuJoCo is imported.
        if not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
            os.environ["MUJOCO_GL"] = "egl"
        runtime = self._load()
        q_init = None if self.home is None else np.asarray(self.home, dtype=float)
        self._driver = runtime.LiteArmMujocoDriver(
            with_ball=self.provide_ball_state,
            max_joint_speed=self.max_joint_speed,
            realtime=self.realtime,
            q_init=q_init,
        )
        self._driver.start()
        self._init_gripper()
        self._opened = True
        self._started_at = time.monotonic()

    def close(self) -> None:
        if not self._opened:
            return
        try:
            if self._driver is not None:
                self._driver.shutdown()
        finally:
            self._driver = None
            self._opened = False

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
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
            gpos = self._read_mujoco_gripper()
            pos = np.concatenate((np.asarray(q, dtype=np.float64), [float(gpos)]))
            vel = np.concatenate((np.asarray(dq, dtype=np.float64), [float(self._gripper_vel)]))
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
            self._write_mujoco_gripper(gval)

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
            self._write_mujoco_gripper(gval)
            with self._lock:
                if getattr(self._driver, "d", None) is not None and self._gripper_qpos_adr is not None:
                    try:
                        self._driver.d.qpos[self._gripper_qpos_adr] = gval
                    except Exception:  # noqa: BLE001
                        pass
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
        with self._lock:
            if self._driver is not None and getattr(self._driver, "arm", None) is not None:
                self._driver.arm.disable()

    @property
    def fault_reason(self) -> str | None:
        if self._driver is None:
            return None
        return getattr(self._driver, "fault_reason", None)

    def scene_snapshot(self):
        if self._driver is None:
            return None
        with self._lock:
            data = getattr(self._driver, "d", None)
            model = getattr(self._driver, "m", None)
            if data is None or model is None:
                return None
            return model, data.qpos.copy(), data.qvel.copy(), float(data.time)

    # -- optional local observation state (simulated ball truth) ------------------

    def local_state_parts(self) -> dict[str, int]:
        """State parts this driver can supply locally (disabled by default)."""
        if not self.provide_ball_state:
            return {}
        return {"ball_pos": 3, "ball_vel": 3}

    def read_local_state_parts(self, parts=None) -> dict[str, np.ndarray]:
        """Read configured local state parts, e.g. simulation ball truth."""
        if not self.provide_ball_state:
            raise DriverError(
                "ball state is not enabled; set driver.config.ball_state.enabled=true with the mujoco plugin"
            )
        requested = set(parts) if parts is not None else set(self.local_state_parts())
        unknown = requested - set(self.local_state_parts())
        if unknown:
            raise DriverError(f"unsupported local state part(s): {sorted(unknown)}")
        with self._lock:
            if self._driver is None:
                raise DriverError("driver is not open")
            getter = getattr(self._driver, "ball_state", None)
            if not callable(getter):
                raise DriverError("MuJoCo driver was not created with ball state")
            try:
                pos, vel = getter()
            except Exception as exc:  # noqa: BLE001
                raise DriverError(f"failed to read ball state: {exc}") from exc
        out: dict[str, np.ndarray] = {}
        if "ball_pos" in requested:
            out["ball_pos"] = np.asarray(pos, dtype=np.float64).reshape(3).copy()
        if "ball_vel" in requested:
            out["ball_vel"] = np.asarray(vel, dtype=np.float64).reshape(3).copy()
        return out

    def reset_episode(self) -> bool:
        """Reset episode-scoped simulation state (drop the ball) when enabled."""
        if not self.provide_ball_state:
            return False
        with self._lock:
            if self._driver is None:
                return False
            reset = getattr(self._driver, "reset_ball", None)
            if not callable(reset):
                return False
            center = np.asarray(self.ball_cfg["ready_center"], dtype=np.float64)
            pos = center + np.array([0.0, 0.0, float(self.ball_cfg["drop_height_m"])])
            try:
                reset(pos, np.asarray(self.ball_cfg["drop_velocity"], dtype=np.float64))
                return True
            except Exception as exc:  # noqa: BLE001
                raise DriverError(f"failed to reset simulation ball: {exc}") from exc

    def scene_set_body_state(
        self,
        name: str,
        position,
        velocity=None,
        *,
        quaternion=None,
    ) -> bool:
        if self._driver is None:
            return False
        with self._lock:
            data = getattr(self._driver, "d", None)
            model = getattr(self._driver, "m", None)
            if data is None or model is None:
                return False
            try:
                import mujoco  # type: ignore
            except ImportError:
                return False
            pos = np.asarray(position, dtype=float).reshape(3)
            vel = None if velocity is None else np.asarray(velocity, dtype=float).reshape(3)
            quat = None if quaternion is None else np.asarray(quaternion, dtype=float).reshape(4)
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(name))
            if body_id < 0:
                # fallback: underlying driver's legacy ball reset
                reset = getattr(self._driver, "reset_ball", None)
                if reset is not None and str(name) in ("ball", "object"):
                    reset(pos, vel)
                    return True
                return False
            jnt_start = int(model.body_jntadr[body_id])
            jnt_num = int(model.body_jntnum[body_id])
            for j in range(jnt_start, jnt_start + jnt_num):
                if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qadr = int(model.jnt_qposadr[j])
                    dadr = int(model.jnt_dofadr[j])
                    data.qpos[qadr : qadr + 3] = pos
                    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0] if quat is None else quat
                    if vel is not None:
                        data.qvel[dadr : dadr + 3] = vel
                        data.qvel[dadr + 3 : dadr + 6] = 0.0
                    mujoco.mj_forward(model, data)
                    return True
            return False


def _legacy_options(ctx: DriverContext) -> dict:
    cfg = ctx.cfg
    if cfg is None:
        return {}
    _, arm = cfg.primary_arm()
    return {
        "mode": "mujoco",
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
    "ball_state",
}


def create(ctx: DriverContext) -> RobotDriver:
    """Entry point factory for the ``mujoco`` simulation driver plugin."""
    unknown = sorted(set(ctx.options) - _ALLOWED_OPTIONS)
    if unknown:
        raise DriverPluginError(
            f"unknown option(s) for driver plugin {ctx.plugin!r}: {', '.join(unknown)}"
        )
    options = _legacy_options(ctx)
    options.update(dict(ctx.options))
    options["read_only"] = ctx.read_only
    options.setdefault("max_joint_speed", ctx.max_joint_speed)
    return LitearmMujocoArmDriver(**options)


__all__ = ["LitearmMujocoArmDriver", "create"]
