"""LiteArm driver adapter over the ping-pong project's ``litearm_driver``.

The project directory is discovered from ``project_dir`` / ``LITEARM_PROJECT_DIR``
or by walking up from this file and the current directory for the usual
``litearm-pingpong/real/litearm_driver.py`` layout.
"""

from __future__ import annotations

import os
import sys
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


def find_project_dir(configured: str | Path | None = None) -> Path:
    """Locate the ``litearm-pingpong`` project directory."""
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    env = os.environ.get("LITEARM_PROJECT_DIR", "").strip()
    if env:
        candidates.append(Path(env).expanduser())

    roots = [Path(__file__).resolve(), Path.cwd().resolve()]
    for root in roots:
        for parent in root.parents:
            candidates.append(parent / "litearm-pingpong-sim2real" / "litearm-pingpong")
            candidates.append(parent / "litearm-pingpong")
            candidates.append(parent)

    for candidate in candidates:
        for base in (candidate, candidate / "litearm-pingpong"):
            if (base / "real" / "litearm_driver.py").is_file():
                return base.resolve()
    raise DriverError(
        "could not locate litearm-pingpong project; set driver.project_dir in station.yaml "
        "or LITEARM_PROJECT_DIR"
    )


def _import_driver_modules(project_dir: Path):
    for path in (project_dir / "real", project_dir / "source"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        import litearm_driver  # type: ignore
        from rebot_lab import litearm as arm_cfg  # type: ignore
    except ImportError as exc:
        raise DriverError(f"failed to import litearm_driver from {project_dir}: {exc}") from exc
    return litearm_driver, arm_cfg


class LitearmArmDriver(ArmDriver):
    """Adapter for RealLiteArmDriver (mode=real), LiteArmMujocoDriver (mode=mujoco),
    and a read-only SDK connection for dry-runs."""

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
        embodiment: str = "litearm-pingpong",
        with_gripper: bool = False,
        gripper: dict | None = None,
    ) -> None:
        if mode not in ("real", "mujoco"):
            raise DriverError(f"unsupported litearm driver mode: {mode!r}")
        self.name = f"litearm:{mode}"
        self.mode = mode
        self.embodiment = str(embodiment or "litearm-pingpong")
        self.port = port
        self.home = None if home is None else np.asarray(home, dtype=float)
        self.max_joint_speed = float(max_joint_speed)
        self.kp_scale = float(kp_scale)
        self.kd_scale = float(kd_scale)
        self.require_grip = bool(require_grip)
        self.set_paddle_payload = bool(set_paddle_payload)
        self.project_dir = find_project_dir(project_dir)
        self.read_only = bool(read_only)
        self.realtime = bool(realtime)
        self._mod = None
        self._arm_cfg = None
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
        self._gripper_joint_id: int | None = None
        self._gripper_actuator_id: int | None = None
        self._gripper_qpos_adr: int | None = None
        self._gripper_dof_adr: int | None = None
        self._gripper_ctrl_adr: int | None = None
        self._gripper_backend = None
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

    # -- gripper backends -------------------------------------------------------

    def _init_gripper(self) -> None:
        if not self.with_gripper:
            return
        if self.mode == "mujoco":
            self._init_mujoco_gripper()
        elif self.mode == "real":
            self._init_real_gripper()

    def _init_mujoco_gripper(self) -> None:
        mod, _ = self._load()
        driver = self._driver
        model = getattr(driver, "m", None)
        if model is None:
            raise DriverError("gripper requires a MuJoCo scene (driver.mode=mujoco)")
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

    def _init_real_gripper(self) -> None:
        if self.read_only:
            return
        try:
            from litegrip import LiteGrip  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise DriverError(
                "real gripper support requires the litegrip SDK (pip install litegrip)"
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
            self._mod, self._arm_cfg = _import_driver_modules(self.project_dir)
        return self._mod, self._arm_cfg

    def open(self) -> None:
        if self._opened:
            return
        if self.mode == "mujoco":
            # Headless servers need an offscreen GL backend before MuJoCo is imported.
            if not os.environ.get("DISPLAY") and not os.environ.get("MUJOCO_GL"):
                os.environ["MUJOCO_GL"] = "egl"
        mod, _ = self._load()
        if self.mode == "real" and self.read_only:
            self._open_read_only(mod)
        elif self.mode == "real":
            motion_check = None
            if self.require_grip:
                try:
                    from litegrip_hold import check_grip  # type: ignore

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
        else:
            # Initialize the simulated arm at the configured home/ready pose so it does not
            # spend the first seconds slewing from the URDF zero pose while the ball falls.
            q_init = None if self.home is None else np.asarray(self.home, dtype=float)
            self._driver = mod.LiteArmMujocoDriver(
                with_ball=True,
                max_joint_speed=self.max_joint_speed,
                realtime=self.realtime,
                q_init=q_init,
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
            if self.mode == "mujoco":
                gpos = self._read_mujoco_gripper()
                gvel = self._gripper_vel
            elif self._sdk_arm is not None:
                gpos = self._gripper_pos
                gvel = 0.0
            else:
                gpos = self._read_real_gripper()
                gvel = 0.0
            pos = np.concatenate((np.asarray(q, dtype=np.float64), [float(gpos)]))
            vel = np.concatenate((np.asarray(dq, dtype=np.float64), [float(gvel)]))
            return float(t), pos, vel

    def write_actuation(self, target: np.ndarray, *, now: float | None = None) -> None:
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        spec = self.actuation_spec()
        if arr.shape != (len(spec),):
            raise DriverError(
                f"target has {arr.size} values, expected {len(spec)}"
            )
        if not np.isfinite(arr).all():
            raise DriverError("target contains non-finite values")
        if self.read_only:
            raise DriverError("driver is read-only (dry-run); refusing to command motors")
        self.command(arr[:7])
        if self.with_gripper:
            gval = float(arr[7])
            if self.mode == "mujoco":
                self._write_mujoco_gripper(gval)
            elif self.mode == "real":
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
            if self.mode == "mujoco":
                self._write_mujoco_gripper(gval)
                with self._lock:
                    if getattr(self._driver, "d", None) is not None and self._gripper_qpos_adr is not None:
                        try:
                            self._driver.d.qpos[self._gripper_qpos_adr] = gval
                        except Exception:  # noqa: BLE001
                            pass
            elif self.mode == "real":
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

    def scene_snapshot(self):
        if self.mode != "mujoco" or self._driver is None:
            return None
        with self._lock:
            data = getattr(self._driver, "d", None)
            model = getattr(self._driver, "m", None)
            if data is None or model is None:
                return None
            return model, data.qpos.copy(), data.qvel.copy(), float(data.time)

    def scene_set_body_state(
        self,
        name: str,
        position,
        velocity=None,
        *,
        quaternion=None,
    ) -> bool:
        if self.mode != "mujoco" or self._driver is None:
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
        "mode": cfg.driver.mode,
        "port": arm.port or None,
        "home": list(arm.home),
        "max_joint_speed": cfg.station.max_speed,
        "kp_scale": arm.kp_scale,
        "kd_scale": arm.kd_scale,
        "require_grip": arm.require_grip,
        "set_paddle_payload": arm.set_paddle_payload,
        "project_dir": cfg.driver.project_dir or None,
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
    """Entry point factory for the ``litearm`` / ``mujoco`` driver plugins."""
    unknown = sorted(set(ctx.options) - _ALLOWED_OPTIONS)
    if unknown:
        raise DriverPluginError(
            f"unknown option(s) for driver plugin {ctx.plugin!r}: {', '.join(unknown)}"
        )
    options = _legacy_options(ctx)
    options.update(dict(ctx.options))
    if ctx.plugin == "mujoco" and "mode" not in dict(ctx.options):
        options["mode"] = "mujoco"
    options["read_only"] = ctx.read_only
    options.setdefault("max_joint_speed", ctx.max_joint_speed)
    return LitearmArmDriver(**options)


def create_local_policy(cfg, checkpoint: str | None = None):
    """Entry point factory for ``policy.backend: local`` (NumpyMLPPolicy from the project)."""
    if not getattr(cfg.policy, "npz_path", ""):
        raise DriverError("policy.npz_path is required when policy.backend is 'local'")
    project = find_project_dir(cfg.driver.project_dir or None)
    _import_driver_modules(project)
    from rebot_lab.policy_io import NumpyMLPPolicy  # type: ignore

    return NumpyMLPPolicy(Path(cfg.policy.npz_path).expanduser())


__all__ = ["LitearmArmDriver", "create", "create_local_policy", "find_project_dir"]
