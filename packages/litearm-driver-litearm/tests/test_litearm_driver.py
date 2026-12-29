from __future__ import annotations

import unittest

from litearm_driver_litearm import LitearmArmDriver
from litearm_station.config import ArmConfig, StationConfig
from litearm_station.drivers import create_driver
from litearm_station.drivers.base import DriverError


def _cfg(**driver_kwargs) -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.embodiment = "litearm"
    cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
    for key, value in driver_kwargs.items():
        setattr(cfg.driver, key, value)
    return cfg


class LitearmDriverPluginTest(unittest.TestCase):
    def test_litearm_driver_describe_uses_embodiment_and_home(self) -> None:
        home = [0.1] * 7
        driver = LitearmArmDriver(
            mode="real",
            home=home,
            max_joint_speed=0.75,
            embodiment="litearm",
        )
        desc = driver.describe()
        self.assertEqual(desc.id, "litearm")
        self.assertEqual(desc.joint_count, 7)
        self.assertEqual(desc.home, tuple(home))
        self.assertEqual(desc.joints[0].velocity, 0.75)

    def test_litearm_plugin_selects_real_driver(self) -> None:
        cfg = _cfg(plugin="litearm", config={"mode": "real"})
        driver = create_driver(cfg, read_only=True)
        self.assertIsInstance(driver, LitearmArmDriver)
        self.assertEqual(driver.mode, "real")
        self.assertTrue(driver.read_only)
        self.assertEqual(driver.describe().id, "litearm")

    def test_unsupported_mode_is_rejected(self) -> None:
        with self.assertRaises(DriverError):
            LitearmArmDriver(mode="sim")


if __name__ == "__main__":
    unittest.main()
