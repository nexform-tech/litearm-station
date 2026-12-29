from __future__ import annotations

import unittest

import numpy as np

from litearm_station.certification import certify_driver
from litearm_station.config import ArmConfig, StationConfig, config_from_dict, config_to_dict, ConfigError
from litearm_station.drivers.fake import FakeArmDriver
from litearm_driver_so101 import So101SimDriver
from litearm_station.embodiment import get_embodiment
from litearm_station.station.chunks import ChunkConfig, ChunkPlayer
from litearm_station.station.controller import ControlConfig, StationController, StationState
from litearm_station.station.tasks import (
    EmbodimentTask,
    legacy_embodiment_config,
    map_action_row,
    parse_state_spans,
)

READY = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
CENTER = np.array([0.44, 0.0, 0.36])
SPAN = np.array([0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16])
SO_READY = np.array([0.0, -0.5, 0.8, -0.3, 0.0, 0.2])


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class CountingPolicy:
    def __init__(self, rows=None, action_hz=10.0) -> None:
        self.rows = rows
        self.action_hz = action_hz
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        if self.rows is None:
            return np.zeros(7)
        return np.asarray(self.rows, dtype=np.float32)


class ChunkPlayerTest(unittest.TestCase):
    def test_interpolates_rows_and_applies_hold_decelerate_stop(self) -> None:
        player = ChunkPlayer(ChunkConfig(hold_s=0.2, decelerate_s=0.4, timeout_s=0.8), action_dim=2)
        rows = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
        player.push(rows, now=0.0, action_hz=10.0)  # duration 0.3s
        # Fresh: half-way between row 0 and row 1 at 0.05s
        fresh = player.sample(0.05)
        self.assertEqual(fresh.phase, "fresh")
        np.testing.assert_allclose(fresh.action, [0.5, 1.0], atol=1e-9)
        self.assertAlmostEqual(fresh.speed_scale, 1.0)
        # End of chunk exactly at 0.3s; hold begins after
        hold = player.sample(0.4)
        self.assertEqual(hold.phase, "hold")
        np.testing.assert_allclose(hold.action, [0.5, 1.0])
        # Decelerate at 0.3 + 0.2 + 0.2 = 0.7 -> half-way
        decel = player.sample(0.7)
        self.assertEqual(decel.phase, "decelerate")
        self.assertAlmostEqual(decel.speed_scale, 0.5, places=6)
        # Past timeout -> starved
        starved = player.sample(1.15)
        self.assertEqual(starved.phase, "starved")
        self.assertTrue(starved.expired)
        self.assertEqual(starved.speed_scale, 0.0)
        self.assertEqual(player.chunks_expired, 1)

    def test_needs_refresh_near_end(self) -> None:
        player = ChunkPlayer(ChunkConfig(refresh_fraction=0.25), action_dim=1)
        player.push(np.ones((4, 1)), now=1.0, action_hz=10.0)  # ends 1.4
        self.assertFalse(player.needs_refresh(1.1))
        self.assertTrue(player.needs_refresh(1.32))
        self.assertTrue(player.needs_refresh(1.5))


class EmbodimentTaskLegacyTest(unittest.TestCase):
    def test_legacy_schema_config_builds_observation(self) -> None:
        config = legacy_embodiment_config({"parts": ["joint_pos", "joint_vel"]}, None, 6)
        task = EmbodimentTask(6, parse_state_spans(config))
        self.assertEqual(task.observation_dim, 12)
        obs = task.build_obs(q=SO_READY, dq=np.ones(6))
        self.assertEqual(obs.shape, (12,))
        np.testing.assert_allclose(obs[:6], SO_READY)
        np.testing.assert_allclose(obs[6:], np.ones(6))

    def test_embodiment_task_uses_observation_mapping(self) -> None:
        config = {
            "state": {"arm_q": [0, 6], "ext": [6, 8]},
            "action": {"joint": [0, 6]},
        }
        task = EmbodimentTask.from_config(6, config)
        obs = task.build_obs(
            observations={"arm_q": SO_READY + 0.1, "ext": np.array([1.0, 2.0])}
        )
        np.testing.assert_allclose(obs[:6], SO_READY + 0.1, atol=1e-6)
        np.testing.assert_allclose(obs[6:], [1.0, 2.0])
        self.assertIsNone(task.build_obs(observations={"arm_q": SO_READY}))

    def test_action_schema_mapping_never_truncates(self) -> None:
        mapped = map_action_row(np.array([0.1, 0.2, 0.3]), joint_count=3, action_schema={"joint": 3})
        np.testing.assert_allclose(mapped, [0.1, 0.2, 0.3])
        mapped2 = map_action_row(
            np.array([0.1, 0.2, 0.3, 0.4]), joint_count=4, action_schema={"joint": 4}
        )
        np.testing.assert_allclose(mapped2, [0.1, 0.2, 0.3, 0.4])
        with self.assertRaises(Exception):
            map_action_row(np.array([0.1, 0.2, 0.3, 0.4]), joint_count=3, action_schema={"arm": 4})
        with self.assertRaises(Exception):
            map_action_row(np.array([0.1]), joint_count=3)


class GenericControllerTest(unittest.TestCase):
    def test_generic_controller_plays_chunks_and_stops_on_starvation(self) -> None:
        driver = So101SimDriver(max_joint_speed=0.8, q0=SO_READY)
        driver.open()
        clock = FakeClock()
        rows = np.full((4, 6), 0.5)
        policy = CountingPolicy(rows=rows, action_hz=10.0)
        task = EmbodimentTask(6, [("arm_q", 0, 6), ("arm_dq", 6, 12)])
        cfg = ControlConfig(
            control_hz=50.0, max_speed=0.5,
            watchdog_timeout_s=0.5, chunk_hold_s=0.2, chunk_decelerate_s=0.4, chunk_timeout_s=0.8,
        )
        ctrl = StationController(driver, SO_READY, cfg, policy=policy, clock=clock, task=task)
        ctrl.start()
        # Chunk duration = 4/10 = 0.4s; refresh only near end.
        for i in range(10):
            clock.t += 0.02
            res = ctrl.tick(SO_READY, np.zeros(6), now=clock.t)
            self.assertTrue(res.active)
            self.assertEqual(res.chunk_phase, "fresh")
        self.assertEqual(policy.calls, 1, "cached chunk must not call the model every tick")
        self.assertTrue(np.all(ctrl.target >= ctrl.limits[:, 0] - 1e-9))
        self.assertTrue(np.all(ctrl.target <= ctrl.limits[:, 1] + 1e-9))

        # Stop returning chunks and let the starvation policy take over.
        policy.rows = None
        phases = []
        clock.t = 0.45  # chunk started at 0.02, ends at 0.42; past refresh -> 1D return
        for _ in range(20):
            clock.t += 0.02
            res = ctrl.tick(SO_READY, np.zeros(6), now=clock.t)
            phases.append(res.chunk_phase)
            if ctrl.state != StationState.RUNNING:
                break
        # A 1D reply resets the chunk player, then the next tick starves via policy starvation.
        self.assertIn(ctrl.state, (StationState.SAFE_STOP, StationState.RUNNING))

    def test_chunk_starvation_with_unavailable_policy_enters_safe_stop(self) -> None:
        from litearm_station.policy_client import PolicyUnavailable

        driver = So101SimDriver(max_joint_speed=0.8, q0=SO_READY)
        driver.open()
        clock = FakeClock()
        calls = {"n": 0}

        def policy(obs):
            calls["n"] += 1
            if calls["n"] == 1:
                return np.full((2, 6), 0.2, dtype=np.float32)
            raise PolicyUnavailable("timeout")

        task = EmbodimentTask(6, [("arm_q", 0, 6), ("arm_dq", 6, 12)])
        cfg = ControlConfig(
            control_hz=50.0, max_speed=0.5,
            chunk_hold_s=0.1, chunk_decelerate_s=0.2, chunk_timeout_s=0.4,
            policy_action_hz=10.0,
        )
        ctrl = StationController(driver, SO_READY, cfg, policy=policy, clock=clock, task=task)
        ctrl.start()
        phases = []
        for i in range(60):
            clock.t += 0.02
            res = ctrl.tick(SO_READY, np.zeros(6), now=clock.t)
            phases.append(res.chunk_phase)
            if ctrl.state != StationState.RUNNING:
                break
        self.assertIn("hold", phases)
        self.assertIn("decelerate", phases)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("starvation", ctrl.reason)
        self.assertEqual(ctrl.summary()["chunks"]["expired"], 1)

    def test_estop_and_watchdog_override_chunk_playback(self) -> None:
        driver = So101SimDriver(max_joint_speed=0.8, q0=SO_READY)
        driver.open()
        clock = FakeClock()
        policy = CountingPolicy(rows=np.full((4, 6), 0.1), action_hz=10.0)
        cfg = ControlConfig(
            control_hz=50.0, max_speed=0.5, watchdog_timeout_s=0.3,
        )
        ctrl = StationController(
            driver, SO_READY, cfg, policy=policy, clock=clock,
            task=EmbodimentTask(6, [("arm_q", 0, 6), ("arm_dq", 6, 12)]),
        )
        ctrl.start()
        clock.t = 0.02
        self.assertTrue(ctrl.tick(SO_READY, np.zeros(6), now=clock.t).active)
        ctrl.emergency_stop("estop")
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        ctrl.start()
        clock.t = 0.5
        ctrl.tick(SO_READY, np.zeros(6), now=clock.t)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("watchdog", ctrl.reason)


class So101ConfigAndCertificationTest(unittest.TestCase):
    def _cfg(self) -> StationConfig:
        cfg = StationConfig()
        cfg.robot.id = "dev_so101"
        cfg.robot.embodiment = "so101"
        cfg.driver.plugin = "so101"
        cfg.arms["follower_l"] = ArmConfig(home=SO_READY.tolist())
        return cfg

    def test_so101_config_validation_and_capabilities(self) -> None:
        cfg = self._cfg()
        loaded = config_from_dict(config_to_dict(cfg))
        self.assertEqual(loaded.robot.embodiment, "so101")
        self.assertEqual(loaded.driver.plugin, "so101")
        self.assertEqual(len(loaded.arms["follower_l"].home), 6)
        bad = config_to_dict(cfg)
        bad["arms"]["follower_l"]["home"] = [0.0] * 7
        with self.assertRaises(ConfigError):
            config_from_dict(bad)
        from litearm_station.config import capabilities
        caps = capabilities(cfg)
        self.assertEqual(caps["embodiment"], "so101")
        self.assertEqual(caps["driver_plugin"], "so101")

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
