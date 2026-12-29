from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from litearm_station.config import ArmConfig, CameraConfig, Credentials, StationConfig
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.policy_client import EmbodimentSpec, PolicyFatal, RemoteEmbodimentPolicy
from litearm_station.settings import Settings
from litearm_station.station.state import StateResolver
from litearm_station.station.tasks import EmbodimentTask, make_task

READY = np.zeros(7)
EMBODIMENT = {
    "state": {
        "arm_q": [0, 7],
        "arm_dq": [7, 14],
        "aux_pos": [14, 17],
        "aux_vel": [17, 20],
    },
    "action": {"joint": [0, 7]},
    "video": {"top": "observation.images.top"},
}


class _FakeDream:
    class DreamError(Exception):
        pass

    class DreamSessionExpired(DreamError):
        pass

    class DreamTimeout(DreamError):
        pass

    class DreamProtocolError(DreamError):
        pass

    def __init__(self) -> None:
        self.opened: list[dict] = []
        self.observations: list[tuple] = []

    def DreamClient(self, *, api_key):  # noqa: N802 - mirrors dream namespace
        fake = self

        class _Client:
            def __init__(self):
                self.closed = False

            def get_models(self):
                return [
                    types.SimpleNamespace(
                        id="local/model",
                        servable=True,
                        cameras=["top"],
                        embodiment="litearm",
                        embodiment_config=EMBODIMENT,
                    )
                ]

            def policy(self, config):
                fake.opened.append(dict(config))

            def set_observation(self, frames, observation, *, timestamp=None):
                fake.observations.append((frames, dict(observation), timestamp))

            def get_action(self):
                return {"per_key": {"action.joint": [[0.1] * 7]}}

            def reset_episode(self):
                return None

            def close(self):
                self.closed = True

        return _Client()


class EmbodimentSpecTest(unittest.TestCase):
    def test_parses_state_and_action_spans(self) -> None:
        spec = EmbodimentSpec.from_config(EMBODIMENT)
        self.assertEqual(spec.state_width, 20)
        self.assertEqual(spec.action_width, 7)
        self.assertEqual(spec.required_state_parts[2], "aux_pos")
        self.assertEqual(spec.video_roles, ("top",))

    def test_rejects_gap_in_state_spans(self) -> None:
        bad = {"state": {"arm_q": [0, 6], "arm_dq": [7, 14]}, "action": {"joint": [0, 7]}}
        with self.assertRaises(PolicyFatal):
            EmbodimentSpec.from_config(bad)


class EmbodimentTaskTest(unittest.TestCase):
    def test_builds_flat_state_vector_from_observations(self) -> None:
        task = EmbodimentTask.from_config(7, EMBODIMENT)
        self.assertIn("aux_pos", task.required_state_parts())
        obs = task.build_obs(
            observations={
                "arm_q": np.arange(7, dtype=float),
                "arm_dq": np.ones(7),
                "aux_pos": np.array([0.4, 0.0, 0.3]),
                "aux_vel": np.array([0.0, 0.0, -1.0]),
            }
        )
        self.assertIsNotNone(obs)
        self.assertEqual(obs.shape, (20,))
        np.testing.assert_allclose(obs[0:7], np.arange(7))
        np.testing.assert_allclose(obs[14:17], [0.4, 0.0, 0.3])

    def test_missing_part_returns_none(self) -> None:
        task = EmbodimentTask.from_config(7, EMBODIMENT)
        obs = task.build_obs(
            observations={
                "arm_q": np.zeros(7),
                "arm_dq": np.zeros(7),
            }
        )
        self.assertIsNone(obs)

    def test_make_task_uses_embodiment_config_when_given(self) -> None:
        task = make_task("litearm", joint_count=7, embodiment_config=EMBODIMENT)
        self.assertIsInstance(task, EmbodimentTask)
        self.assertEqual(task.observation_dim, 20)


class RemoteEmbodimentPolicyTest(unittest.TestCase):
    def test_open_sends_state_parts_frames_and_parses_action_parts(self) -> None:
        fake = _FakeDream()
        wrapper = types.SimpleNamespace(**{k: getattr(_FakeDream, k) for k in (
            "DreamError", "DreamSessionExpired", "DreamTimeout", "DreamProtocolError"
        )})
        wrapper.DreamClient = fake.DreamClient
        settings = Settings(api_key="lta_key", checkpoint="local/model", strict=True, retries=0)
        with mock.patch("litearm_station.policy_client._settings.ensure_dream_importable"), \
                mock.patch.dict(sys.modules, {"dream": wrapper}):
            policy = RemoteEmbodimentPolicy(settings, READY, prompt="demo").open()
            obs = np.arange(20, dtype=float)
            action = policy(obs)
        self.assertEqual(fake.opened[0]["checkpoint"], "local/model")
        self.assertEqual(fake.opened[0]["embodiment"], EMBODIMENT)
        frames, observation, _ = fake.observations[0]
        self.assertEqual(list(frames), ["video.top"])
        self.assertEqual(observation["prompt"], "demo")
        np.testing.assert_allclose(observation["state.arm_q"], np.arange(7))
        np.testing.assert_allclose(observation["state.aux_pos"], np.arange(14, 17))
        self.assertEqual(action.shape, (1, 7))
        np.testing.assert_allclose(action[0], [0.1] * 7)
        self.assertEqual(policy.required_state_parts, ["arm_q", "arm_dq", "aux_pos", "aux_vel"])


class LocalStateDriver(FakeArmDriver):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.reset_calls = 0

    def local_state_parts(self):
        return {"aux_pos": 3, "aux_vel": 3}

    def read_local_state_parts(self, parts=None):
        return {"aux_pos": np.array([0.44, 0.0, 0.4]), "aux_vel": np.zeros(3)}

    def reset_episode(self) -> bool:
        self.reset_calls += 1
        return True


class RequiredPolicy:
    required_state_parts = ["aux_pos", "aux_vel"]
    embodiment_config = EMBODIMENT
    dream_client = None
    stats = None

    def __call__(self, obs):
        return np.zeros(7)

    def close(self):
        return None


class PreflightTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name

    def tearDown(self):
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def _cfg(self) -> StationConfig:
        cfg = StationConfig()
        cfg.robot.id = "dev_1"
        cfg.robot.embodiment = "litearm"
        cfg.driver.mode = "fake"
        cfg.arms["follower_l"] = ArmConfig(home=READY.tolist())
        cfg.station.heartbeat_interval_s = 0.05
        cfg.station.lease_ttl_s = 0.2
        cfg.station.heartbeat_timeout_s = 0.3
        cfg.cameras["top"] = CameraConfig(type="fake")
        return cfg

    def test_start_refused_when_driver_cannot_provide_required_parts(self) -> None:
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        driver = FakeArmDriver(q0=READY)
        service = StationService(
            self._cfg(), creds, driver=driver, policy_factory=lambda: RequiredPolicy(),
            live_enabled=False, local=True,
        )
        service.start()
        try:
            res = service.command("start")
            self.assertFalse(res["ok"])
            self.assertIn("aux_pos", res["message"])
            self.assertNotEqual(service.snapshot()["station"]["state"], "running")
        finally:
            service.shutdown()

    def test_start_allowed_when_driver_supplies_local_parts(self) -> None:
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        driver = LocalStateDriver(q0=READY)
        service = StationService(
            self._cfg(), creds, driver=driver, policy_factory=lambda: RequiredPolicy(),
            live_enabled=False, local=True,
        )
        service.start()
        try:
            res = service.command("start")
            self.assertTrue(res["ok"], res)
            self.assertGreaterEqual(driver.reset_calls, 1)
        finally:
            service.shutdown()


class StateResolverTest(unittest.TestCase):
    def test_reads_core_and_local_parts(self) -> None:
        driver = LocalStateDriver(q0=READY)
        driver.open()
        resolver = StateResolver(driver, actuation=driver.actuation_spec())
        self.assertIn("arm_q", resolver.available_parts())
        self.assertIn("aux_pos", resolver.available_parts())
        values = resolver.read(
            {"arm_q": 7, "arm_dq": 7, "aux_pos": 3},
            pos=np.zeros(7),
            vel=np.ones(7),
        )
        self.assertEqual(values["arm_q"].shape, (7,))
        np.testing.assert_allclose(values["aux_pos"], [0.44, 0.0, 0.4])
        with self.assertRaises(Exception):
            resolver.read({"missing": 3}, pos=np.zeros(7), vel=np.zeros(7))


if __name__ == "__main__":
    unittest.main()
