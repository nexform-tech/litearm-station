from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

import litearm_station.observations as obs_mod
from litearm_station.config import ObservationConfig, StationConfig
from litearm_station.drivers.base import ActuatorSpec
from litearm_station.observations import (
    BaseObservationProvider,
    ObservationPipeline,
    ObservationPluginError,
    ObservationSample,
    ObservationUnavailable,
    build_observation_pipeline,
)

ACTUATION = (
    ActuatorSpec("joint1", "joint", -1.0, 1.0, 1.0),
    ActuatorSpec("joint2", "joint", -1.0, 1.0, 1.0),
    ActuatorSpec("gripper", "gripper", 0.0, 1.0, 1.0, "normalized"),
)


class _Provider(BaseObservationProvider):
    def __init__(self, name="p", provides=None, samples=None, error=None):
        self.name = name
        self._provides = provides if provides is not None else {}
        self._samples = samples
        self._error = error
        self.calls = 0
        self.reset_calls = 0
        self.closed = False

    def open(self, ctx):
        super().open(ctx)

    def close(self):
        self.closed = True

    def provides(self):
        return dict(self._provides)

    def read(self, parts, *, now):
        self.calls += 1
        if self._error is not None:
            raise self._error
        out = {}
        for part in parts:
            out[part] = (self._samples or {}).get(part)
        return out

    def reset_episode(self):
        self.reset_calls += 1
        return True


class ObservationPipelineTest(unittest.TestCase):
    def test_core_parts_and_provider_merge(self) -> None:
        provider = _Provider(
            name="ext",
            provides={"obj_pos": 3},
            samples={"obj_pos": ObservationSample([1, 2, 3], timestamp=1.0, age_s=0.0)},
        )
        pipeline = ObservationPipeline([provider], actuation=ACTUATION, action_width=3)
        self.assertEqual(pipeline.observation_parts()["arm_q"], 2)
        self.assertEqual(pipeline.observation_parts()["gripper"], 1)
        self.assertEqual(pipeline.observation_parts()["last_action"], 3)
        self.assertEqual(pipeline.observation_parts()["obj_pos"], 3)
        values = pipeline.values(
            {"arm_q": 2, "gripper": 1, "obj_pos": 3, "last_action": 3},
            now=1.0,
            pos=np.array([0.1, 0.2, 0.7]),
            vel=np.zeros(3),
            last_action=np.array([1.0, 2.0, 3.0]),
        )
        np.testing.assert_allclose(values["arm_q"], [0.1, 0.2])
        np.testing.assert_allclose(values["gripper"], [0.7])
        np.testing.assert_allclose(values["obj_pos"], [1, 2, 3])
        np.testing.assert_allclose(values["last_action"], [1, 2, 3])

    def test_extra_overrides_core(self) -> None:
        pipeline = ObservationPipeline([], actuation=ACTUATION, action_width=3)
        values = pipeline.values(
            {"last_action": 3},
            now=0.0,
            pos=np.zeros(3),
            vel=np.zeros(3),
            last_action=np.zeros(3),
            extra={"last_action": np.array([4.0, 5.0, 6.0])},
        )
        np.testing.assert_allclose(values["last_action"], [4, 5, 6])

    def test_duplicate_part_conflict_raises(self) -> None:
        p1 = _Provider(name="a", provides={"obj": 3})
        p2 = _Provider(name="b", provides={"obj": 3})
        with self.assertRaises(ObservationPluginError) as ctx:
            ObservationPipeline([p1, p2], actuation=ACTUATION)
        self.assertIn("obj", str(ctx.exception))

    def test_provider_cannot_shadow_core_part(self) -> None:
        p = _Provider(name="a", provides={"arm_q": 2})
        with self.assertRaises(ObservationPluginError):
            ObservationPipeline([p], actuation=ACTUATION)

    def test_missing_none_invalid_stale_make_unavailable(self) -> None:
        samples = {
            "ok": ObservationSample([1.0], timestamp=0.0, age_s=0.0),
            "none": None,
            "invalid": ObservationSample([1.0], timestamp=0.0, age_s=0.0, valid=False),
            "stale": ObservationSample([1.0], timestamp=0.0, age_s=0.9),
            "nan": ObservationSample([np.nan], timestamp=0.0, age_s=0.0),
        }
        provider = _Provider(
            name="p",
            provides={k: 1 for k in samples},
            samples=samples,
        )
        pipeline = ObservationPipeline([provider], max_age_s=0.5)
        with self.assertRaises(ObservationUnavailable) as ctx:
            pipeline.values({"ok": 1, "none": 1, "invalid": 1, "stale": 1, "nan": 1}, now=0.0)
        self.assertEqual(
            sorted(ctx.exception.missing), ["invalid", "nan", "none", "stale"]
        )
        self.assertEqual(len(pipeline.values({"ok": 1}, now=0.0)), 1)

    def test_provider_error_is_counted_not_raised(self) -> None:
        provider = _Provider(name="bad", provides={"x": 1}, error=RuntimeError("boom"))
        pipeline = ObservationPipeline([provider])
        with self.assertRaises(ObservationUnavailable) as ctx:
            pipeline.values({"x": 1}, now=0.0)
        self.assertEqual(ctx.exception.missing, ["x"])
        self.assertIn("boom", ctx.exception.reasons["x"])
        self.assertEqual(pipeline.provider_errors["bad"], 1)
        with self.assertRaises(ObservationUnavailable):
            pipeline.values({"x": 1}, now=0.0)
        self.assertEqual(pipeline.provider_errors["bad"], 2)

    def test_missing_width_mismatch(self) -> None:
        provider = _Provider(
            name="p",
            provides={"obj": 3},
            samples={"obj": ObservationSample([1, 2], timestamp=0.0, age_s=0.0)},
        )
        pipeline = ObservationPipeline([provider])
        with self.assertRaises(ObservationUnavailable):
            pipeline.values({"obj": 3}, now=0.0)

    def test_unknown_plugin_error_lists_available(self) -> None:
        with mock.patch.object(obs_mod, "observation_entry_points", return_value=[]):
            cfg = StationConfig()
            cfg.observations["x"] = ObservationConfig(plugin="missing-plugin")
            with self.assertRaises(ObservationPluginError) as ctx:
                build_observation_pipeline(cfg)
        self.assertIn("missing-plugin", str(ctx.exception))
        self.assertIn("available", str(ctx.exception))

    def test_build_pipeline_explicit_and_auto_plugin(self) -> None:
        provider = _Provider(name="ball", provides={"ball_pos": 3})

        class EP:
            name = "ball"
            value = "tests:ball"

            def load(self):
                return lambda ctx: provider

        # explicit config
        cfg = StationConfig()
        cfg.observations["ball"] = ObservationConfig(plugin="ball")
        with mock.patch.object(obs_mod, "observation_entry_points", return_value=[EP()]):
            pipeline = build_observation_pipeline(cfg)
        self.assertEqual(pipeline.provider_names, ["ball"])
        self.assertIn("ball_pos", pipeline.observation_parts())
        self.assertTrue(pipeline.reset_episode())
        self.assertEqual(provider.reset_calls, 1)
        pipeline.close()
        self.assertTrue(provider.closed)

        # auto discovery requires factory.auto == True
        auto_provider = _Provider(name="ball", provides={"ball_pos": 3})

        def factory(ctx):
            return auto_provider

        factory.auto = True  # type: ignore[attr-defined]

        class AutoEP:
            name = "ball"
            value = "tests:auto"

            def load(self):
                return factory

        with mock.patch.object(obs_mod, "observation_entry_points", return_value=[AutoEP()]):
            pipeline = build_observation_pipeline(StationConfig())
        self.assertEqual(pipeline.provider_names, ["ball"])


class _SceneDriver:
    name = "scene"
    read_only = False

    def __init__(self):
        self.ball_pos = np.array([0.4, 0.0, 0.5])
        self.ball_vel = np.array([0.0, 0.0, -1.0])
        self.reset_calls = []

    def scene_snapshot(self):
        qpos = np.zeros(10)
        qpos[7:10] = self.ball_pos
        qvel = np.zeros(10)
        qvel[7:10] = self.ball_vel
        return object(), qpos, qvel, 1.0

    def scene_set_body_state(self, name, position, velocity=None, *, quaternion=None):
        self.reset_calls.append((name, np.asarray(position).copy(), velocity))
        return True


class BallObserverPluginTest(unittest.TestCase):
    def test_sim_observer_reads_scene_and_resets_ball(self) -> None:
        from litearm_observer_ball import create

        driver = _SceneDriver()
        cfg = StationConfig()
        cfg.station.ready_center = [0.44, 0.0, 0.36]
        cfg.station.ball_drop_height_m = 0.25
        ctx = obs_mod.ObservationContext(plugin="ball", config={}, driver=driver, cfg=cfg)
        provider = create(ctx)
        provider.open(ctx)
        self.assertEqual(dict(provider.provides()), {"ball_pos": 3, "ball_vel": 3})
        out = provider.read({"ball_pos", "ball_vel"}, now=2.0)
        np.testing.assert_allclose(out["ball_pos"].value, [0.4, 0.0, 0.5])
        np.testing.assert_allclose(out["ball_vel"].value, [0.0, 0.0, -1.0])
        self.assertTrue(provider.reset_episode())
        name, pos, vel = driver.reset_calls[0]
        self.assertEqual(name, "ball")
        np.testing.assert_allclose(pos, [0.44, 0.0, 0.36 + 0.25])


if __name__ == "__main__":
    unittest.main()
