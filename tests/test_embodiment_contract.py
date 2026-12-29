from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from litearm_station.config import ArmConfig, CameraConfig, Credentials, ObservationConfig, StationConfig
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.policy_client import EmbodimentSpec, PolicyFatal, RemoteEmbodimentPolicy
from litearm_station.settings import Settings
from litearm_station.station.tasks import EmbodimentTask, make_task

READY = np.zeros(7)
CENTER = np.array([0.44, 0.0, 0.36])
EMBODIMENT = {
    "state": {
        "arm_q": [0, 7],
        "arm_dq": [7, 14],
        "ball_pos": [14, 17],
        "ball_vel": [17, 20],
        "last_action": [20, 27],
    },
    "action": {"bounce_action": [0, 7]},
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
                        embodiment="litearm-pingpong",
                        embodiment_config=EMBODIMENT,
                    )
                ]

            def policy(self, config):
                fake.opened.append(dict(config))

            def set_observation(self, frames, observation, *, timestamp=None):
                fake.observations.append((frames, dict(observation), timestamp))

            def get_action(self):
                return {"per_key": {"action.bounce_action": [[0.1] * 7]}}

            def reset_episode(self):
                return None

            def close(self):
                self.closed = True

        return _Client()


class EmbodimentSpecTest(unittest.TestCase):
    def test_parses_state_and_action_spans(self) -> None:
        spec = EmbodimentSpec.from_config(EMBODIMENT)
        self.assertEqual(spec.state_width, 27)
        self.assertEqual(spec.action_width, 7)
        self.assertEqual(spec.required_state_parts[2], "ball_pos")
        self.assertEqual(spec.video_roles, ("top",))

    def test_rejects_gap_in_state_spans(self) -> None:
        bad = {"state": {"arm_q": [0, 6], "arm_dq": [7, 14]}, "action": {"joint": [0, 7]}}
        with self.assertRaises(PolicyFatal):
            EmbodimentSpec.from_config(bad)


class EmbodimentTaskTest(unittest.TestCase):
    def test_builds_flat_state_vector_from_observations(self) -> None:
        task = EmbodimentTask.from_config(7, EMBODIMENT)
        self.assertIn("ball_pos", task.required_state_parts())
        obs = task.build_obs(
            observations={
                "arm_q": np.arange(7, dtype=float),
                "arm_dq": np.ones(7),
                "ball_pos": np.array([0.4, 0.0, 0.3]),
                "ball_vel": np.array([0.0, 0.0, -1.0]),
                "last_action": np.zeros(7),
            }
        )
        self.assertIsNotNone(obs)
        self.assertEqual(obs.shape, (27,))
        np.testing.assert_allclose(obs[0:7], np.arange(7))
        np.testing.assert_allclose(obs[14:17], [0.4, 0.0, 0.3])

    def test_missing_part_returns_none(self) -> None:
        task = EmbodimentTask.from_config(7, EMBODIMENT)
        obs = task.build_obs(
            observations={
                "arm_q": np.zeros(7),
                "arm_dq": np.zeros(7),
                "last_action": np.zeros(7),
            }
        )
        self.assertIsNone(obs)

    def test_make_task_uses_embodiment_config_when_given(self) -> None:
        task = make_task(
            "litearm-pingpong",
            joint_count=7,
            ready=READY,
            ready_center=CENTER,
            embodiment_config=EMBODIMENT,
        )
        self.assertIsInstance(task, EmbodimentTask)
        self.assertEqual(task.observation_dim, 27)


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
            policy = RemoteEmbodimentPolicy(
                settings, READY, CENTER, prompt="bounce"
            ).open()
            obs = np.arange(27, dtype=float)
            action = policy(obs)
        self.assertEqual(fake.opened[0]["checkpoint"], "local/model")
        self.assertEqual(fake.opened[0]["embodiment"], EMBODIMENT)
        frames, observation, _ = fake.observations[0]
        self.assertEqual(list(frames), ["video.top"])
        self.assertEqual(observation["prompt"], "bounce")
        np.testing.assert_allclose(observation["state.arm_q"], np.arange(7))
        np.testing.assert_allclose(observation["state.ball_pos"], np.arange(14, 17))
        self.assertEqual(action.shape, (1, 7))
        np.testing.assert_allclose(action[0], [0.1] * 7)
        self.assertEqual(policy.required_state_parts, ["arm_q", "arm_dq", "ball_pos", "ball_vel", "last_action"])


class RequiredPolicy:
    required_state_parts = ["ball_pos", "ball_vel"]
    embodiment_config = EMBODIMENT
    dream_client = None
    stats = None

    def __call__(self, obs):
        return np.zeros(7)

    def close(self):
        return None


class _FakeObservationEntryPoint:
    def __init__(self, name: str, factory) -> None:
        self.name = name
        self.value = f"tests:{name}"
        self._factory = factory

    def load(self):
        return self._factory


class _BallPartsProvider:
    name = "fake-ball"

    def __init__(self) -> None:
        self.reset_calls = 0

    def open(self, ctx) -> None:
        self.ctx = ctx

    def close(self) -> None:
        pass

    def provides(self):
        return {"ball_pos": 3, "ball_vel": 3}

    def read(self, parts, *, now):
        from litearm_station.observations import ObservationSample

        out = {}
        if "ball_pos" in parts:
            out["ball_pos"] = ObservationSample(
                np.array([0.44, 0.0, 0.4]), timestamp=now, age_s=0.0
            )
        if "ball_vel" in parts:
            out["ball_vel"] = ObservationSample(np.zeros(3), timestamp=now, age_s=0.0)
        return out

    def reset_episode(self) -> bool:
        self.reset_calls += 1
        return True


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
        cfg.robot.embodiment = "litearm-pingpong"
        cfg.driver.mode = "fake"
        cfg.arms["follower_l"] = ArmConfig(home=READY.tolist())
        cfg.station.heartbeat_interval_s = 0.05
        cfg.station.lease_ttl_s = 0.2
        cfg.station.heartbeat_timeout_s = 0.3
        cfg.cameras["top"] = CameraConfig(type="fake")
        return cfg

    def test_start_refused_when_driver_cannot_provide_required_parts(self) -> None:
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        driver = FakeArmDriver(q0=READY)  # no ball source configured
        service = StationService(
            self._cfg(), creds, driver=driver, policy_factory=lambda: RequiredPolicy(),
            live_enabled=False, local=True,
        )
        service.start()
        try:
            res = service.command("start")
            self.assertFalse(res["ok"])
            self.assertIn("ball_pos", res["message"])
            self.assertNotEqual(service.snapshot()["station"]["state"], "running")
        finally:
            service.shutdown()

    def test_start_allowed_when_provider_supplies_required_parts(self) -> None:
        import litearm_station.observations as obs_mod

        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        cfg = self._cfg()
        cfg.observations["ball"] = ObservationConfig(plugin="fake-ball")
        provider = _BallPartsProvider()
        entry = _FakeObservationEntryPoint("fake-ball", lambda ctx: provider)
        driver = FakeArmDriver(q0=READY)
        with mock.patch.object(obs_mod, "observation_entry_points", return_value=[entry]):
            service = StationService(
                cfg, creds, driver=driver, policy_factory=lambda: RequiredPolicy(),
                live_enabled=False, local=True,
            )
            service.start()
        try:
            res = service.command("start")
            self.assertTrue(res["ok"], res)
            self.assertGreaterEqual(provider.reset_calls, 1)
        finally:
            service.shutdown()


if __name__ == "__main__":
    unittest.main()
