"""Phase 2 station tests: postprocess golden vector, last_action feedback, config."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from litearm_station.config import (
    ConfigError,
    StationConfig,
    config_from_dict,
    config_to_dict,
)
from litearm_station.contract import ContractResolver
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import control_config
from litearm_station.station.controller import ControlConfig, StationController
from litearm_station.station.state import StateResolver
from litearm_station.station.tasks import EmbodimentTask

ROOT = Path(__file__).resolve().parents[1]


def _golden() -> dict:
    raw = (ROOT / "contracts" / "postprocess-v1-golden.json").read_text(encoding="utf-8")
    assert hashlib.sha256(raw.encode("utf-8")).hexdigest() == (
        "f5fd0672dbae59ba4c3cfa441693041b55b1f141772e32637136eebaaf47853a"
    )
    return json.loads(raw)


class GoldenPostprocessTest(unittest.TestCase):
    def test_station_postprocess_matches_legacy_ema_window_golden(self) -> None:
        golden = _golden()
        params = golden["params"]
        width = int(golden["width"])
        ready = np.asarray(params["ready"], dtype=np.float64)
        driver = FakeArmDriver(max_joint_speed=1.0, q0=ready)
        driver.open()
        cfg = ControlConfig(
            control_hz=float(params["control_hz"]),
            max_speed=1.0,
            ema_alpha=float(params["ema_alpha"]),
            postprocess_ready=tuple(float(v) for v in params["ready"]),
            postprocess_span=tuple(float(v) for v in params["span"]),
            postprocess_max_speed=float(params["max_speed"]),
            postprocess_level_offset=tuple(float(v) for v in params["level_offset"]),
        )
        ctrl = StationController(
            driver,
            ready,
            cfg,
            clock=lambda: 0.0,
            task=EmbodimentTask(width, [("arm_q", 0, width)]),
        )
        outputs = []
        now = 0.0
        for row in golden["scaled_sequence"]:
            now += 1.0 / float(params["control_hz"])
            ctrl._apply_contract_action(
                np.asarray(row, dtype=np.float64), speed_scale=1.0, now=now
            )
            outputs.append(ctrl.target.copy())
        np.testing.assert_allclose(
            np.asarray(outputs), np.asarray(golden["expected_targets"]), atol=1e-6
        )
        # last_action feedback is the actual executed target.
        np.testing.assert_allclose(
            ctrl.last_action_feedback, outputs[-1], atol=1e-9
        )
        driver.close()

    def test_level_offset_is_applied_by_station(self) -> None:
        ready = np.zeros(7, dtype=np.float64)
        driver = FakeArmDriver(max_joint_speed=1.0, q0=ready)
        driver.open()
        cfg = ControlConfig(
            control_hz=50.0,
            max_speed=1.0,
            ema_alpha=1.0,
            postprocess_ready=tuple([0.0] * 7),
            postprocess_span=tuple([1.0] * 7),
            postprocess_level_offset=tuple([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )
        ctrl = StationController(driver, ready, cfg, clock=lambda: 0.0,
                                 task=EmbodimentTask(7, [("arm_q", 0, 7)]))
        ctrl._apply_contract_action(np.zeros(7), speed_scale=1.0, now=0.02)
        # window maps 0 -> ready(0); slew from 0 stays 0; offset subtracts 0.05 on joint 1.
        self.assertAlmostEqual(float(ctrl.target[0]), -0.05, places=6)
        driver.close()


class LastActionFeedbackTest(unittest.TestCase):
    def test_last_action_observation_is_actual_written_target(self) -> None:
        ready = np.zeros(7, dtype=np.float64)
        driver = FakeArmDriver(max_joint_speed=1.0, q0=ready)
        driver.open()
        observations_seen: list[np.ndarray] = []

        class JumpPolicy:
            action_hz = 50.0
            action_space = "joint"

            def __call__(self, obs):
                observations_seen.append(np.asarray(obs, dtype=np.float64).copy())
                return np.full(7, 0.9, dtype=np.float64)

        task = EmbodimentTask(
            7,
            [("arm_q", 0, 7), ("arm_dq", 7, 14), ("last_action", 14, 21)],
        )
        resolver = StateResolver(driver)
        ctrl = StationController(
            driver,
            ready,
            ControlConfig(control_hz=50.0, max_speed=0.2, ema_alpha=1.0),
            policy=JumpPolicy(),
            clock=lambda: 0.0,
            task=task,
            state_resolver=resolver,
            actuation_spec=driver.actuation_spec(),
        )
        ctrl.start()
        first = ctrl.tick(ready, np.zeros(7), now=0.02)
        self.assertTrue(first.active)
        # Slew limits the jump to max_speed*dt = 0.2*0.02 = 0.004 (driver velocity also 1.0).
        np.testing.assert_allclose(first.target, np.full(7, 0.004), atol=1e-9)
        self.assertEqual(len(observations_seen), 1)
        np.testing.assert_allclose(observations_seen[0][14:21], np.zeros(7), atol=1e-9)

        second = ctrl.tick(ready, np.zeros(7), now=0.04)
        self.assertTrue(second.active)
        self.assertEqual(len(observations_seen), 2)
        # Second observation carries the previous actually written target as last_action.
        np.testing.assert_allclose(
            observations_seen[1][14:21], first.target, atol=1e-9
        )
        np.testing.assert_allclose(ctrl.last_action_feedback, second.target, atol=1e-9)
        driver.close()

    def test_preflight_accepts_station_provided_last_action(self) -> None:
        ready = np.zeros(7, dtype=np.float64)
        driver = FakeArmDriver(max_joint_speed=1.0, q0=ready)
        driver.open()
        resolver = StateResolver(driver)
        self.assertIn("last_action", resolver.available_parts())
        contract = ContractResolver(
            StationConfig(), driver, resolver, actuation_spec=driver.actuation_spec()
        )
        result = contract.preflight(
            None,
            embodiment_config={
                "state": {
                    "arm_q": [0, 7],
                    "arm_dq": [7, 14],
                    "last_action": [14, 21],
                },
                "action": {"joint": [0, 7]},
                "video": {},
            },
        )
        self.assertTrue(result.ok, result.errors)
        driver.close()


class PostprocessConfigTest(unittest.TestCase):
    def test_policy_postprocess_round_trips_and_validates(self) -> None:
        raw = config_to_dict(StationConfig())
        raw["policy"]["postprocess"] = {
            "window": {"ready": [0.1] * 7, "span": [0.05] * 7},
            "ema_alpha": 0.3,
            "max_speed": 1.0,
            "level_offset": [0.0] * 7,
        }
        cfg = config_from_dict(raw)
        self.assertEqual(cfg.policy.postprocess["ema_alpha"], 0.3)
        cc = control_config(cfg)
        self.assertEqual(len(cc.postprocess_ready or ()), 7)
        self.assertAlmostEqual(cc.ema_alpha, 0.3)
        self.assertEqual(len(cc.postprocess_level_offset), 7)

        bad = json.loads(json.dumps(raw))
        bad["policy"]["postprocess"]["unknown"] = 1
        with self.assertRaises(ConfigError):
            config_from_dict(bad)
        bad_offset = json.loads(json.dumps(raw))
        bad_offset["policy"]["postprocess"]["level_offset"] = [0.0]
        with self.assertRaises(ConfigError):
            config_from_dict(bad_offset)
        bad_span = json.loads(json.dumps(raw))
        bad_span["policy"]["postprocess"]["window"]["span"] = [0.0] * 7
        with self.assertRaises(ConfigError):
            config_from_dict(bad_span)

    def test_contract_fallback_fields_emit_deprecation_warning(self) -> None:
        raw = config_to_dict(StationConfig())
        raw["policy"]["embodiment_config"] = {"state": {"arm_q": [0, 7]}, "action": {"joint": [0, 7]}}
        with self.assertWarns(DeprecationWarning):
            config_from_dict(raw)

    def test_postprocess_in_station_switch_can_disable(self) -> None:
        cfg = StationConfig()
        cfg.policy.postprocess = {
            "window": {"ready": [0.0] * 7, "span": [0.1] * 7},
            "ema_alpha": 0.3,
        }
        with mock.patch.dict("os.environ", {"POSTPROCESS_IN_STATION": "off"}, clear=False):
            cc = control_config(cfg)
        self.assertIsNone(cc.postprocess_ready)
        self.assertEqual(cc.ema_alpha, 1.0)


if __name__ == "__main__":
    unittest.main()
