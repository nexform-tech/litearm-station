"""MuJoCo LiteArm simulation driver (development/demo only, never drives hardware)."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from litearm_driver_litearm.geometry import paddle as arm_cfg
from litearm_driver_litearm.runtime import (
    DEFAULT_DEPLOY_SPEED,
    DEFAULT_RAMP_SPEED,
    NUM_JOINTS,
    LiteArmBaseDriver,
)

from .scene import arm_mjcf, ball_mjcf
from .scene import spec


class LiteArmMujocoDriver(LiteArmBaseDriver):
    """Calibrated LiteArm SE + 139.1 g penhold paddle MuJoCo driver (same 0.5 ms physics)."""

    def __init__(
        self,
        with_ball: bool = False,
        max_joint_speed: float = DEFAULT_DEPLOY_SPEED,
        realtime: bool = False,
        q_init: Optional[np.ndarray] = None,
    ):
        import mujoco as mj

        self.mj = mj
        self.m = arm_mjcf.build_model(with_ball=with_ball)
        self.d = mj.MjData(self.m)
        self.pose = arm_cfg.LiteArmPose(self.m.jnt_range[:NUM_JOINTS])
        super().__init__(self.pose.window, max_joint_speed=max_joint_speed)
        self.with_ball = bool(with_ball)
        self.realtime = bool(realtime)
        self.substeps = round(spec.CONTROL_DT / ball_mjcf.PHYSICS_DT)
        q0 = self.pose.home.copy() if q_init is None else np.asarray(q_init, dtype=float).copy()
        self.d.qpos[:NUM_JOINTS] = q0
        self.d.ctrl[:NUM_JOINTS] = q0
        if self.with_ball:
            self.d.qpos[7:10] = arm_cfg.READY_CENTER + [0.0, 0.0, spec.BOUNCE.BALL_RADIUS + 0.25]
            self.d.qpos[10:14] = [1.0, 0.0, 0.0, 0.0]
        mj.mj_forward(self.m, self.d)
        self._target = q0.copy()
        self._sent = q0.copy()
        self._park_pose = q0.copy()
        self._wall = time.perf_counter()
        self.viewer = None  # optional passive MuJoCo viewer; synced on every tick (including ramps)

    def start(self) -> None:
        self._wall = time.perf_counter()
        print(f"[mujoco-litearm] ready, q0={np.round(self.d.qpos[:NUM_JOINTS], 3)} rad, "
              f"max_speed={self.max_joint_speed:.2f} rad/s")

    def reset_ball(self, pos: np.ndarray, vel: Optional[np.ndarray] = None) -> None:
        if not self.with_ball:
            raise RuntimeError("Driver was created with with_ball=False")
        self.d.qpos[7:10] = np.asarray(pos, dtype=float)
        self.d.qpos[10:14] = [1.0, 0.0, 0.0, 0.0]
        self.d.qvel[7:13] = 0.0
        if vel is not None:
            self.d.qvel[7:10] = np.asarray(vel, dtype=float)
        self.mj.mj_forward(self.m, self.d)

    def ball_state(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.with_ball:
            raise RuntimeError("Driver was created with with_ball=False")
        return self.d.qpos[7:10].copy(), self.d.qvel[7:10].copy()

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        return float(self.d.time), self.d.qpos[:NUM_JOINTS].copy(), self.d.qvel[:NUM_JOINTS].copy()

    def command(self, q_target: np.ndarray) -> None:
        self._target = self._clamp(q_target)

    def tick(self) -> None:
        step = self.max_joint_speed * spec.CONTROL_DT
        next_sent = self._sent + np.clip(self._target - self._sent, -step, step)
        inc = (next_sent - self._sent) / self.substeps
        for i in range(self.substeps):
            self.d.ctrl[:NUM_JOINTS] = self._sent + (i + 1) * inc
            self.mj.mj_step(self.m, self.d)
        self._sent = next_sent
        if self.realtime:
            self._wall += spec.CONTROL_DT
            delay = self._wall - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self._wall = time.perf_counter()
        if self.viewer is not None:
            self.viewer.sync()

    def shutdown(self) -> None:
        if self._park_pose is not None:
            self.ramp_to(self._park_pose, max_vel=DEFAULT_RAMP_SPEED, settle_s=0.2)
        print("[mujoco-litearm] parked and closed")
