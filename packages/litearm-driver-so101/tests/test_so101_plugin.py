from __future__ import annotations

import unittest

import numpy as np

from litearm_driver_so101 import So101SimDriver
from litearm_station.certification import certify_driver
from litearm_station.config import ArmConfig, StationConfig

SO_READY = np.array([0.0, -0.5, 0.8, -0.3, 0.0, 0.2])


class So101CertificationTest(unittest.TestCase):
    def _cfg(self) -> StationConfig:
        cfg = StationConfig()
        cfg.robot.id = "dev_so101"
        cfg.robot.embodiment = "so101"
        cfg.driver.plugin = "so101"
        cfg.arms["follower_l"] = ArmConfig(home=SO_READY.tolist())
        return cfg

    def test_certification_suite_passes_for_so101(self) -> None:
        report = certify_driver(self._cfg(), plugin="so101", long_run_steps=300)
        self.assertTrue(report["passed"], report)
        for name in ("dry_run", "limits", "estop", "disconnect", "watchdog", "long_run"):
            self.assertIn(name, report["checks"])
            self.assertTrue(report["checks"][name]["ok"], report["checks"][name])

    def test_so101_driver_limits_and_embodiment(self) -> None:
        drv = So101SimDriver(max_joint_speed=0.8, q0=SO_READY)
        desc = drv.describe()
        self.assertEqual(desc.id, "so101")
        self.assertEqual(desc.joint_count, 6)
        drv.open()
        with self.assertRaises(Exception):
            drv.command(np.zeros(7))
        with self.assertRaises(Exception):
            drv.command(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5.0]))


if __name__ == "__main__":
    unittest.main()
