from __future__ import annotations

import unittest

import numpy as np

from litearm_station.actions import AbsoluteActuationAdapter
from litearm_station.drivers.base import ActuatorSpec, ArmDriver, DriverError, RobotDriver
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.observations import ObservationPipeline
from litearm_station.station.controller import ControlConfig, StationController, StationState
from litearm_station.station.tasks import EmbodimentTask


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class ChunkPolicy:
    def __init__(self, rows, action_hz=10.0):
        self.rows = rows
        self.action_hz = action_hz
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        return self.rows


class ActuatorSpecTest(unittest.TestCase):
    def test_validation_and_serialization(self) -> None:
        spec = ActuatorSpec("gripper", "gripper", 0.0, 1.0, 0.5, "normalized")
        self.assertEqual(spec.to_dict()["unit"], "normalized")
        with self.assertRaises(ValueError):
            ActuatorSpec("", "joint", -1, 1, 1)
        with self.assertRaises(ValueError):
            ActuatorSpec("j", "wheel", -1, 1, 1)
        with self.assertRaises(ValueError):
            ActuatorSpec("j", "joint", 1, 1, 1)
        with self.assertRaises(ValueError):
            ActuatorSpec("j", "joint", -1, 1, 0)

    def test_legacy_driver_default_adapter(self) -> None:
        driver = FakeArmDriver()
        spec = driver.actuation_spec()
        self.assertEqual(len(spec), 7)
        self.assertTrue(all(a.kind == "joint" for a in spec))
        t, pos, vel = driver.read_actuation()
        self.assertEqual(pos.shape, (7,))
        driver.open()
        target = np.array([0.1, -0.1, 0.2, 0.0, 0.1, -0.1, 0.1])
        driver.write_actuation(target, now=0.0)
        np.testing.assert_allclose(driver.state()[1] if False else driver._target, target)

    def test_gripper_driver_without_override_is_refused(self) -> None:
        class BrokenFake(FakeArmDriver):
            def actuation_spec(self):
                base = list(super().actuation_spec())
                base.append(ActuatorSpec("gripper", "gripper", 0.0, 1.0, 1.0, "normalized"))
                return tuple(base)

            def read_actuation(self):
                return RobotDriver.read_actuation(self)

            def write_actuation(self, target, *, now=None):
                return RobotDriver.write_actuation(self, target, now=now)

        drv = BrokenFake()
        drv.open()
        with self.assertRaises(DriverError):
            drv.read_actuation()
        with self.assertRaises(DriverError):
            RobotDriver.write_actuation(drv, np.zeros(8), now=0.0)

    def test_fake_gripper_read_write_and_capabilities(self) -> None:
        driver = FakeArmDriver(max_joint_speed=1.0, q0=np.zeros(7), gripper_range=(0.0, 1.0))
        driver.open()
        spec = driver.actuation_spec()
        self.assertEqual(len(spec), 8)
        self.assertEqual(spec[7].kind, "gripper")
        caps = driver.capabilities()
        self.assertEqual(len(caps["actuators"]), 8)
        self.assertEqual(caps["actuators"][7]["kind"], "gripper")
        target = np.r_[np.zeros(7), 0.6]
        driver.write_actuation(target, now=0.0)
        for _ in range(30):
            driver.tick()
        _, pos, vel = driver.read_actuation()
        self.assertAlmostEqual(float(pos[7]), 0.6, places=6)
        self.assertGreater(float(vel[7]), 0.0)


class ControllerActuationTest(unittest.TestCase):
    def _make(self, policy, gripper_range=(0.0, 1.0), cfg=None):
        driver = FakeArmDriver(
            max_joint_speed=1.0, q0=np.zeros(7), gripper_range=gripper_range
        )
        driver.open()
        ready = np.r_[np.zeros(7), 0.0]
        task = EmbodimentTask(
            8,
            [("arm_q", 0, 7), ("arm_dq", 7, 14), ("gripper", 14, 15), ("last_action", 15, 23)],
        )
        pipeline = ObservationPipeline(
            [], actuation=driver.actuation_spec(), action_width=8
        )
        adapter = AbsoluteActuationAdapter()
        adapter.configure(model=None, actuation=driver.actuation_spec(), config={})
        ctrl = StationController(
            driver,
            ready,
            cfg or ControlConfig(control_hz=50.0, max_speed=1.0, chunk_hold_s=0.1, chunk_decelerate_s=0.2, chunk_timeout_s=0.4),
            policy=policy,
            clock=FakeClock(),
            task=task,
            action_adapter=adapter,
            observation_pipeline=pipeline,
            actuation_spec=driver.actuation_spec(),
            action_dim=8,
        )
        return driver, ctrl

    def test_eight_dimensional_action_chunk_drives_gripper(self) -> None:
        rows = np.tile(np.r_[np.full(7, 0.2), 0.5], (4, 1))
        policy = ChunkPolicy(rows, action_hz=10.0)
        driver, ctrl = self._make(policy)
        ctrl.start()
        ctrl.clock.t = 0.0
        for _ in range(5):
            ctrl.clock.t += 0.02
            res = ctrl.tick(np.r_[np.zeros(7), 0.0], np.zeros(8), now=ctrl.clock.t)
            self.assertTrue(res.active)
            self.assertEqual(res.target.shape, (8,))
            driver.tick()
        self.assertEqual(policy.calls, 1)
        _, pos, _ = driver.read_actuation()
        self.assertGreater(pos[7], 0.0)
        self.assertLessEqual(ctrl.target[7], 1.0)

    def test_action_width_mismatch_raises_through_controller(self) -> None:
        driver, ctrl = self._make(lambda obs: np.zeros(7))
        ctrl.start()
        res = ctrl.tick(np.r_[np.zeros(7), 0.0], np.zeros(8), now=0.0)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("shape", res.policy_error)

    def test_chunk_starvation_hold_decelerate_stop(self) -> None:
        calls = {"n": 0}

        def policy(obs):
            calls["n"] += 1
            if calls["n"] == 1:
                return np.tile(np.r_[np.full(7, 0.2), 0.1], (2, 1))
            from litearm_station.policy_client import PolicyUnavailable

            raise PolicyUnavailable("timeout")

        driver, ctrl = self._make(policy)
        ctrl.start()
        phases = []
        for i in range(60):
            ctrl.clock.t += 0.02
            res = ctrl.tick(np.r_[np.zeros(7), 0.0], np.zeros(8), now=ctrl.clock.t)
            phases.append(res.chunk_phase)
            if ctrl.state != StationState.RUNNING:
                break
        self.assertIn("hold", phases)
        self.assertIn("decelerate", phases)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("starvation", ctrl.reason)

    def test_generic_ema_option(self) -> None:
        rows = np.tile(np.r_[np.full(7, 0.5), 1.0], (1, 1))
        cfg = ControlConfig(control_hz=50.0, max_speed=1.0, ema_alpha=0.5, chunk_timeout_s=1.1)
        driver, ctrl = self._make(lambda obs: rows, cfg=cfg)
        ctrl.start()
        res = ctrl.tick(np.r_[np.zeros(7), 0.0], np.zeros(8), now=0.0)
        # First smooth step moves half way toward 0.5 (but slew clamps to 0.02)
        self.assertAlmostEqual(float(ctrl._filtered_target[0]), 0.25, places=6)
        self.assertGreater(float(res.target[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
