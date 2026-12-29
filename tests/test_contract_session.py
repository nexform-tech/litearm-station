from __future__ import annotations

import base64
import sys
import types
import unittest
from unittest import mock

import numpy as np

from litearm_station.cameras import CameraManager
from litearm_station.cameras.base import FakeCamera
from litearm_station.config import CameraConfig, PolicyConfig, StationConfig
from litearm_station.drivers.base import ActuatorSpec
from litearm_station.policy_client import ContractSession, PolicyFatal
from litearm_station.settings import Settings

READY = np.zeros(7)
SPEC8 = tuple(ActuatorSpec(f"joint{i + 1}", "joint", -1.0, 1.0, 1.0) for i in range(7)) + (
    ActuatorSpec("gripper", "gripper", 0.0, 1.0, 1.0, "normalized"),
)
CONFIG7 = {
    "state": {"arm_q": [0, 7], "arm_dq": [7, 14], "last_action": [14, 21]},
    "action": {"bounce_action": [0, 7]},
    "video": {"top": "observation.images.top"},
}
CONFIG8 = {
    "state": {"arm_q": [0, 7], "arm_dq": [7, 14], "gripper": [14, 15], "last_action": [15, 23]},
    "action": {"right_arm": [0, 7], "right_grip": [7, 8]},
    "video": {"wrist": "observation.images.wrist"},
}


def make_fake_dream(model_record, action_reply):
    class DreamError(Exception):
        pass

    class DreamSessionExpired(DreamError):
        pass

    class DreamTimeout(DreamError):
        pass

    class DreamProtocolError(DreamError):
        pass

    state = {"opened": [], "observations": []}

    class DreamClient:
        def __init__(self, *, api_key):
            self.closed = False

        def get_models(self):
            return [model_record]

        def policy(self, config):
            state["opened"].append(dict(config))

        def set_observation(self, frames, observation, *, timestamp=None):
            state["observations"].append((frames, dict(observation), timestamp))

        def get_action(self):
            return action_reply

        def reset_episode(self):
            return None

        def close(self):
            self.closed = True

    ns = types.SimpleNamespace(
        DreamError=DreamError,
        DreamSessionExpired=DreamSessionExpired,
        DreamTimeout=DreamTimeout,
        DreamProtocolError=DreamProtocolError,
        DreamClient=DreamClient,
    )
    return ns, state


class ContractSessionTest(unittest.TestCase):
    def _open(self, model_record, reply, **kwargs):
        dream_ns, state = make_fake_dream(model_record, reply)
        settings = Settings(api_key="lta_key", checkpoint="local/model", strict=True, retries=0)
        with mock.patch("litearm_station.policy_client._settings.ensure_dream_importable"), \
                mock.patch.dict(sys.modules, {"dream": dream_ns}):
            policy = ContractSession(settings, READY, None, **kwargs).open()
            return policy, state, dream_ns

    def test_width_mismatch_rejected_without_truncation(self) -> None:
        record = types.SimpleNamespace(
            id="local/model", servable=True, embodiment="litearm-pingpong",
            embodiment_config=CONFIG8,
        )
        reply = {"per_key": {"action.right_arm": [[0.0] * 7], "action.right_grip": [[0.2]]}}
        with self.assertRaises(PolicyFatal):
            # width 8 action vs 7 joints / 7 expected actuators
            self._open(record, reply)

    def test_eight_dim_contract_accepts_gripper_action(self) -> None:
        record = types.SimpleNamespace(
            id="local/model", servable=True, embodiment="litearm-pingpong",
            embodiment_config=CONFIG8,
        )
        reply = {"per_key": {"action.right_arm": [[0.1] * 7], "action.right_grip": [[0.2]]}}
        policy, state, _ = self._open(record, reply, actuation_spec=SPEC8)
        obs = np.zeros(23)
        out = policy(obs)
        self.assertEqual(out.shape, (1, 8))
        np.testing.assert_allclose(out[0], [0.1] * 7 + [0.2])
        self.assertEqual(state["opened"][0]["strict"], True)
        self.assertEqual(state["opened"][0]["embodiment"], CONFIG8)
        self.assertEqual(policy.required_state_parts, ["arm_q", "arm_dq", "gripper", "last_action"])

    def test_model_embodiment_mismatch_rejected(self) -> None:
        record = types.SimpleNamespace(
            id="local/model", servable=True, embodiment="so101",
            embodiment_config=CONFIG7,
        )
        reply = {"per_key": {"action.bounce_action": [[0.0] * 7]}}
        with self.assertRaises(PolicyFatal) as ctx:
            self._open(record, reply, expected_embodiment="litearm-pingpong")
        self.assertIn("embodiment", str(ctx.exception))

    def test_action_part_missing_rejected(self) -> None:
        record = types.SimpleNamespace(
            id="local/model", servable=True, embodiment="litearm-pingpong",
            embodiment_config=CONFIG8,
        )
        reply = {"per_key": {"action.right_arm": [[0.1] * 7]}}
        policy, _state, _ = self._open(record, reply, actuation_spec=SPEC8)
        with self.assertRaises(PolicyFatal):
            policy(np.zeros(23))

    def test_real_camera_frames_are_base64_without_data_url(self) -> None:
        cfg = StationConfig()
        cfg.cameras["top"] = CameraConfig(type="fake", role="top")
        cfg.policy.camera_hz = 10.0
        cfg.policy.video_max_age_s = 0.3
        manager = CameraManager(cfg, background=False)
        record = types.SimpleNamespace(
            id="local/model", servable=True, embodiment="litearm-pingpong",
            embodiment_config=CONFIG7,
        )
        reply = {"per_key": {"action.bounce_action": [[0.0] * 7]}}
        policy, state, _ = self._open(
            record, reply, expected_embodiment="litearm-pingpong",
            camera_manager=manager,
        )
        policy(np.zeros(21))
        frames, _obs, _ts = state["observations"][0]
        self.assertEqual(list(frames), ["video.top"])
        self.assertFalse(frames["video.top"].startswith("data:"))
        raw = base64.b64decode(frames["video.top"])
        self.assertTrue(raw.startswith(b"\xff\xd8"))
        self.assertEqual(policy.video_missing_roles, [])

    def test_missing_video_role_uses_placeholder_and_records_warning(self) -> None:
        cfg = StationConfig()
        manager = CameraManager(cfg, background=False)
        record = types.SimpleNamespace(
            id="local/model", servable=True, embodiment="litearm-pingpong",
            embodiment_config=CONFIG7,
        )
        reply = {"per_key": {"action.bounce_action": [[0.0] * 7]}}
        policy, state, _ = self._open(
            record, reply, expected_embodiment="litearm-pingpong", camera_manager=manager
        )
        policy(np.zeros(21))
        frames, _obs, _ts = state["observations"][0]
        self.assertEqual(list(frames), ["video.top"])
        self.assertEqual(policy.video_missing_roles, ["top"])


if __name__ == "__main__":
    unittest.main()
