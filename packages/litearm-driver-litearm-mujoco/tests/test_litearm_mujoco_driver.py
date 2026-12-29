from __future__ import annotations

import unittest

import numpy as np

from litearm_driver_litearm_mujoco import LitearmMujocoArmDriver
from litearm_station.cameras import CameraError
from litearm_station.config import ArmConfig, StationConfig
from litearm_station.drivers import create_driver
from litearm_station.drivers.base import DriverError


def _cfg(**driver_kwargs) -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_sim_1"
    cfg.robot.serial = "LA4-SIM-001"
    cfg.robot.embodiment = "litearm"
    cfg.arms["follower_l"] = ArmConfig(port="", home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
    for key, value in driver_kwargs.items():
        setattr(cfg.driver, key, value)
    return cfg


class LitearmMujocoPluginTest(unittest.TestCase):
    def test_describe_uses_embodiment_and_home(self) -> None:
        home = [0.1] * 7
        driver = LitearmMujocoArmDriver(mode="mujoco", home=home, max_joint_speed=0.75)
        desc = driver.describe()
        self.assertEqual(desc.id, "litearm")
        self.assertEqual(desc.joint_count, 7)
        self.assertEqual(desc.home, tuple(home))
        self.assertEqual(desc.joints[0].velocity, 0.75)

    def test_mujoco_registered_driver_selects_simulation_driver(self) -> None:
        cfg = _cfg(plugin="mujoco", config={"realtime": True, "ball_state": {"enabled": True}})
        driver = create_driver(cfg, read_only=True)
        self.assertIsInstance(driver, LitearmMujocoArmDriver)
        self.assertEqual(driver.mode, "mujoco")
        self.assertTrue(driver.realtime)
        self.assertEqual(driver.local_state_parts(), {"ball_pos": 3, "ball_vel": 3})

    def test_real_mode_is_rejected_by_simulation_plugin(self) -> None:
        with self.assertRaises(DriverError):
            LitearmMujocoArmDriver(mode="real")

    def test_simulation_scene_builds_with_ball_state(self) -> None:
        driver = LitearmMujocoArmDriver(
            mode="mujoco",
            ball_state={"enabled": True, "ready_center": [0.44, 0.0, 0.36], "drop_height_m": 0.25},
        )
        driver.open()
        try:
            self.assertIsNotNone(driver.scene_snapshot())
            self.assertTrue(driver.reset_episode())
            parts = driver.read_local_state_parts()
            self.assertEqual(parts["ball_pos"].shape, (3,))
            self.assertEqual(parts["ball_vel"].shape, (3,))
            self.assertGreater(parts["ball_pos"][2], 0.36)
            driver.command(np.asarray(driver._driver.pose.home, dtype=float))
            driver.tick()
        finally:
            driver.close()

    def test_camera_factory_rejects_non_mujoco_driver(self) -> None:
        from litearm_driver_litearm_mujoco.cameras import create_mujoco_camera

        with self.assertRaises(CameraError):
            create_mujoco_camera("top", None, driver=object())


if __name__ == "__main__":
    unittest.main()
