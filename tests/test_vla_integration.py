from __future__ import annotations

import os
import tempfile
import time
import unittest

import numpy as np

from litearm_station.config import ArmConfig, CameraConfig, Credentials, StationConfig
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService

CONFIG8 = {
    "state": {
        "arm_q": [0, 7],
        "arm_dq": [7, 14],
        "gripper": [14, 15],
        "last_action": [15, 23],
    },
    "action": {"right_arm": [0, 7], "right_grip": [7, 8]},
    "video": {"wrist": "observation.images.wrist"},
}


class FakeVlaPolicy:
    action_hz = 30.0
    action_space = "joint"
    embodiment_config = CONFIG8
    required_state_parts = ["arm_q", "arm_dq", "gripper", "last_action"]

    def __init__(self) -> None:
        self.calls = 0
        self.obs: list[np.ndarray] = []

    def __call__(self, obs):
        self.calls += 1
        self.obs.append(np.asarray(obs))
        row = np.r_[np.full(7, 0.15), 0.5]
        return np.tile(row, (10, 1)).astype(np.float32)

    def close(self) -> None:
        pass


class VlaServiceIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def _cfg(self, with_camera: bool = True) -> StationConfig:
        cfg = StationConfig()
        cfg.robot.id = "dev_1"
        cfg.robot.embodiment = "litearm-pingpong"
        cfg.driver.mode = "fake"
        cfg.arms["follower_l"] = ArmConfig(home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
        cfg.station.heartbeat_interval_s = 0.05
        cfg.station.lease_ttl_s = 0.2
        cfg.station.heartbeat_timeout_s = 0.3
        if with_camera:
            cfg.cameras["wrist_cam"] = CameraConfig(type="fake", role="wrist")
        return cfg

    def test_eight_dim_vla_model_plays_chunks_and_drives_gripper(self) -> None:
        cfg = self._cfg()
        policy = FakeVlaPolicy()
        driver = FakeArmDriver(
            max_joint_speed=0.5,
            q0=np.array(cfg.arms["follower_l"].home),
            gripper_range=(0.0, 1.0),
        )
        service = StationService(
            cfg, Credentials(), driver=driver, policy_factory=lambda: policy,
            live_enabled=False, local=True,
        )
        service.start()
        try:
            self.assertEqual([a.kind for a in service._actuation].count("gripper"), 1)
            res = service.command("start")
            self.assertTrue(res["ok"], res)
            time.sleep(0.15)
            self.assertGreaterEqual(policy.calls, 1)
            self.assertEqual(policy.obs[0].shape, (23,))
            caps = service._runtime_capabilities()
            self.assertEqual(caps["action_adapter"], "absolute_actuation")
            self.assertIn("wrist", caps["video_roles"])
            self.assertEqual(len(caps["actuators"]), 8)
            snap = service.snapshot()
            self.assertEqual(snap["station"]["state"], "running")
            # gripper command target moved toward 0.5
            self.assertGreater(float(service.controller.target[7]), 0.0)
        finally:
            service.shutdown()

    def test_required_video_role_missing_refuses_start(self) -> None:
        cfg = self._cfg(with_camera=False)
        cfg.policy.require_video_roles = ["wrist"]
        policy = FakeVlaPolicy()
        driver = FakeArmDriver(
            max_joint_speed=0.5,
            q0=np.array(cfg.arms["follower_l"].home),
            gripper_range=(0.0, 1.0),
        )
        service = StationService(
            cfg, Credentials(), driver=driver, policy_factory=lambda: policy,
            live_enabled=False, local=True,
        )
        service.start()
        try:
            res = service.command("start")
            self.assertFalse(res["ok"])
            self.assertIn("wrist", res["message"])
            self.assertNotEqual(service.snapshot()["station"]["state"], "running")
            self.assertIsNone(service.policy)
        finally:
            service.shutdown()

    def test_missing_video_role_warns_but_allows_start(self) -> None:
        cfg = self._cfg(with_camera=False)
        policy = FakeVlaPolicy()
        driver = FakeArmDriver(
            max_joint_speed=0.5,
            q0=np.array(cfg.arms["follower_l"].home),
            gripper_range=(0.0, 1.0),
        )
        service = StationService(
            cfg, Credentials(), driver=driver, policy_factory=lambda: policy,
            live_enabled=False, local=True,
        )
        service.start()
        try:
            res = service.command("start")
            self.assertTrue(res["ok"], res)
            snap = service.snapshot()
            self.assertIn("video_missing:wrist", snap["station"]["contract_warnings"])
        finally:
            service.shutdown()


if __name__ == "__main__":
    unittest.main()
