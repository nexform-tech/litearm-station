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

from ..embodiment import EmbodimentDescription, resolve_embodiment
from .base import ArmDriver, DriverError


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

    def describe(self) -> EmbodimentDescription:
        return resolve_embodiment(
            self.embodiment,
            joint_count=7,
            home=self.home,
            max_velocity=self.max_joint_speed,
        )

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

    def ball_state(self):
        with self._lock:
            if self._driver is not None and hasattr(self._driver, "ball_state"):
                return self._driver.ball_state()
            return None

    def reset_ball(self, pos: np.ndarray, vel: np.ndarray | None = None) -> bool:
        if self.mode != "mujoco" or self.read_only:
            return False
        with self._lock:
            reset = getattr(self._driver, "reset_ball", None)
            if reset is None or not getattr(self._driver, "with_ball", False):
                return False
            reset(np.asarray(pos, dtype=float), None if vel is None else np.asarray(vel, dtype=float))
            return True

    def mujoco_scene_snapshot(self):
        if self.mode != "mujoco" or self._driver is None:
            return None
        with self._lock:
            data = getattr(self._driver, "d", None)
            model = getattr(self._driver, "m", None)
            if data is None or model is None:
                return None
            return model, data.qpos.copy(), data.qvel.copy(), float(data.time)
