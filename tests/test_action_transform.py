from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import numpy as np

from litearm_station.config import ConfigError, StationConfig, config_from_dict, config_to_dict
from litearm_station.drivers.base import ActuatorSpec
from litearm_station.policy_client import ContractSession
from litearm_station.settings import Settings
from litearm_station.station.action_transform import (
    ActionTransform,
    ActionTransformError,
    check_action_part_mapping,
)

SPEC8 = tuple(ActuatorSpec(f"joint{i + 1}", "joint", -3.0, 3.0, 1.0) for i in range(7)) + (
    ActuatorSpec("gripper", "gripper", 0.0, 0.04, 1.0, "m"),
)
SPEC7 = tuple(ActuatorSpec(f"joint{i + 1}", "joint", -3.0, 3.0, 1.0) for i in range(7))


class ActionTransformTest(unittest.TestCase):
    def test_part_name_mapping_reorders_columns(self) -> None:
        transform = ActionTransform(
            {"mode": "auto"},
            action_parts=[("right_grip", 1), ("right_arm", 7)],
            actuation_spec=SPEC8,
        )
        row = np.array([0.5] + [0.1 * i for i in range(1, 8)])
        out = transform.transform_chunk(row)
        np.testing.assert_allclose(out[:7], [0.1 * i for i in range(1, 8)])
        self.assertAlmostEqual(float(out[7]), 0.5)

    def test_explicit_actuator_mapping_and_unknown_rejected(self) -> None:
        transform = ActionTransform(
            {"mode": "auto", "parts": {"torque": {"actuator": ["joint2", "joint1"]}}},
            action_parts=[("torque", 2)],
            actuation_spec=SPEC8[:2],
        )
        out = transform.transform_chunk(np.array([1.0, 2.0]))
        np.testing.assert_allclose(out, [2.0, 1.0])
        with self.assertRaises(ActionTransformError):
            ActionTransform(
                {"mode": "auto"},
                action_parts=[("mystery", 2)],
                actuation_spec=SPEC7,
            )
        with self.assertRaises(ActionTransformError):
            ActionTransform(
                {"mode": "auto", "parts": {"arm": {"actuator": ["joint2"]}}},
                action_parts=[("arm", 7)],
                actuation_spec=SPEC7,
            )
        errors = check_action_part_mapping(
            {"state": {"arm_q": [0, 7]}, "action": {"mystery": [0, 7]}},
            SPEC7,
        )
        self.assertTrue(errors)
        self.assertIn("mystery", errors[0])

    def test_scale_offset_clip_absolute(self) -> None:
        transform = ActionTransform(
            {
                "mode": "auto",
                "parts": {"joint": {"scale": 2.0, "offset": 0.5, "clip": [-1.0, 1.5]}},
            },
            action_parts=[("joint", 3)],
            actuation_spec=SPEC7[:3],
        )
        out = transform.transform_chunk(np.array([[0.0, 1.0, -2.0]]))
        np.testing.assert_allclose(out[0], [0.5, 1.5, -1.0])

    def test_delta_accumulates_from_previous_target(self) -> None:
        transform = ActionTransform(
            {"mode": "auto", "parts": {"joint": {"mode": "delta", "scale": 0.5}}},
            action_parts=[("joint", 2)],
            actuation_spec=SPEC7[:2],
            ready=[0.1, -0.1],
        )
        rows = np.array([[2.0, -2.0], [2.0, 2.0], [0.0, 2.0]])
        out = transform.transform_chunk(rows)
        np.testing.assert_allclose(out, [[1.1, -1.1], [2.1, -0.1], [2.1, 0.9]])
        # Next chunk starts from the commanded target unless overridden.
        out2 = transform.transform_chunk(np.array([[2.0, 0.0]]), prev_target=[0.0, 0.0])
        np.testing.assert_allclose(out2, [[1.0, 0.0]])

    def test_velocity_integrates_with_dt(self) -> None:
        transform = ActionTransform(
            {"mode": "auto", "parts": {"joint": {"mode": "velocity", "scale": 2.0}}},
            action_parts=[("joint", 2)],
            actuation_spec=SPEC7[:2],
            action_hz=10.0,
            ready=[0.0, 0.0],
        )
        out = transform.transform_chunk(np.array([[1.0, -1.0], [1.0, -1.0]]))
        np.testing.assert_allclose(out, [[0.2, -0.2], [0.4, -0.4]])

    def test_gripper_conventions_binarize_and_invert(self) -> None:
        transform = ActionTransform(
            {
                "mode": "auto",
                "parts": {
                    "right_grip": {
                        "convention": "closed0_open1",
                        "invert": True,
                        "binarize": True,
                    }
                },
            },
            action_parts=[("right_grip", 1), ("right_arm", 7)],
            actuation_spec=SPEC8,
        )
        rows = np.array([[0.0] + [0.0] * 7, [1.0] + [0.0] * 7])
        out = transform.transform_chunk(rows)
        # inverted: input 0 -> 1 (open -> upper), input 1 -> 0 (closed -> lower)
        self.assertAlmostEqual(float(out[0, 7]), 0.04)
        self.assertAlmostEqual(float(out[1, 7]), 0.0)

        scaled = ActionTransform(
            {
                "mode": "auto",
                "parts": {"gripper": {"convention": "normalized", "scale": 0.0425}},
            },
            action_parts=[("gripper", 1)],
            actuation_spec=(ActuatorSpec("gripper", "gripper", 0.0, 0.05, 1.0, "m"),),
        )
        out = scaled.transform_chunk(np.array([[0.0], [1.0], [0.5]]))
        np.testing.assert_allclose(out[:, 0], [0.0, 0.0425, 0.02125])

    def test_contract_delta_metadata_and_unknown_transform(self) -> None:
        transform = ActionTransform(
            {"mode": "auto"},
            action_parts=[("joint", 2)],
            actuation_spec=SPEC7[:2],
            contract_parts={"joint": {"delta": True, "kind": "arm"}},
        )
        out = transform.transform_chunk(np.array([[0.1, 0.2], [0.1, 0.2]]))
        np.testing.assert_allclose(out, [[0.1, 0.2], [0.2, 0.4]])
        with self.assertRaises(ActionTransformError):
            ActionTransform(
                {"mode": "auto", "parts": {"joint": {"mode": "bogus"}}},
                action_parts=[("joint", 2)],
                actuation_spec=SPEC7[:2],
            )
        with self.assertRaises(ActionTransformError):
            ActionTransform(
                {"mode": "weird"},
                action_parts=[("joint", 2)],
                actuation_spec=SPEC7[:2],
            )

    def test_passthrough_and_width_validation(self) -> None:
        transform = ActionTransform(
            {"mode": "passthrough"},
            action_parts=[("joint", 2)],
            actuation_spec=SPEC7[:2],
        )
        out = transform.transform_chunk(np.array([[1.0, 2.0]]))
        np.testing.assert_allclose(out, [[1.0, 2.0]])
        with self.assertRaises(ActionTransformError):
            transform.transform_chunk(np.array([[1.0]]))
        with self.assertRaises(ActionTransformError):
            transform.transform_chunk(np.array([[np.nan, 1.0]]))

    def test_config_validation_rejects_unknown_fields(self) -> None:
        raw = config_to_dict(StationConfig())
        raw["policy"]["action_transform"] = {"mode": "auto", "parts": {"joint": {"bogus": 1}}}
        with self.assertRaises(ConfigError):
            config_from_dict(raw)


class ContractSessionTransformTest(unittest.TestCase):
    def test_session_applies_action_transform_to_reply(self) -> None:
        class DreamError(Exception):
            pass

        state = {"observations": [], "opened": []}

        class DreamClient:
            def __init__(self, *, api_key):
                pass

            def get_models(self):
                return [
                    types.SimpleNamespace(
                        id="local/model",
                        servable=True,
                        embodiment="litearm",
                        embodiment_config={
                            "state": {"arm_q": [0, 7]},
                            "action": {"joint": [0, 7]},
                            "video": {},
                        },
                    )
                ]

            def policy(self, config):
                state["opened"].append(dict(config))

            def set_observation(self, frames, observation, *, timestamp=None):
                state["observations"].append((frames, dict(observation), timestamp))

            def get_action(self):
                return {"per_key": {"action.joint": [[0.1] * 7, [0.1] * 7]}}

            def reset_episode(self):
                pass

            def close(self):
                pass

        ns = types.SimpleNamespace(DreamError=DreamError, DreamClient=DreamClient)
        settings = Settings(api_key="lta_key", checkpoint="local/model", action_hz=10.0)
        with mock.patch.dict(sys.modules, {"dream": ns}), \
                mock.patch("litearm_station.policy_client.fetch_contract_extras", return_value={}):
            policy = ContractSession(
                settings,
                np.zeros(7),
                actuation_spec=SPEC7,
                action_width=7,
                action_transform={
                    "mode": "auto",
                    "parts": {"joint": {"mode": "delta", "scale": 2.0}},
                },
            ).open()
        out = policy(np.zeros(7))
        self.assertEqual(out.shape, (2, 7))
        np.testing.assert_allclose(out[0], [0.2] * 7)
        np.testing.assert_allclose(out[1], [0.4] * 7)
        policy.close()


if __name__ == "__main__":
    unittest.main()
