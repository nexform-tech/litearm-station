from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from litearm_station.actions import (
    AbsoluteActuationAdapter,
    ActionAdapterError,
    ActionAdapterRegistry,
    ActionPluginError,
    default_action_adapter_registry,
    resolve_action_adapter,
)
from litearm_station.config import ActionConfig, ArmConfig, PolicyConfig, StationConfig
from litearm_station.drivers.base import ActuatorSpec
from litearm_adapter_pingpong import EmaJointTargets, PingpongActionAdapter

ACTUATION7 = tuple(ActuatorSpec(f"joint{i + 1}", "joint", -3.0, 3.0, 1.0) for i in range(7))
READY = np.array([-2.2, -0.7, 0.2, -2.5, -1.5, 0.5, -0.2])
SPAN = np.array([0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16])


def _load_deploy_ema():
    path = (
        Path(__file__).resolve().parents[2]
        / "litearm-pingpong-sim2real"
        / "litearm-pingpong"
        / "source"
        / "rebot_lab"
        / "policy_io.py"
    )
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_deploy_policy_io", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EmaJointTargets


class AbsoluteAdapterTest(unittest.TestCase):
    def test_passthrough_and_width_mismatch(self) -> None:
        adapter = AbsoluteActuationAdapter()
        adapter.configure(model=None, actuation=ACTUATION7, config={})
        action = np.linspace(-0.5, 0.5, 7)
        out = adapter.to_target(action, obs={}, now=0.0)
        np.testing.assert_allclose(out, action)
        with self.assertRaises(ActionAdapterError):
            adapter.to_target(np.zeros(8), obs={}, now=0.0)
        self.assertEqual(adapter.observation_parts(obs_contract={}, now=0.0), {})


class PingpongAdapterTest(unittest.TestCase):
    def _configure(self, **overrides):
        adapter = PingpongActionAdapter()
        cfg = {
            "ready": READY.tolist(),
            "span": SPAN.tolist(),
            "action_scale": 0.85,
            "ema_alpha": 0.3,
            "max_speed": 1.0,
            "control_hz": 50.0,
            "level_offset": np.zeros(7).tolist(),
        }
        cfg.update(overrides)
        adapter.configure(model=None, actuation=ACTUATION7, config=cfg)
        return adapter

    def test_bitwise_equivalent_to_deploy_formula(self) -> None:
        deploy_ema_cls = _load_deploy_ema()
        adapter = self._configure()
        limits = np.column_stack((READY - SPAN, READY + SPAN))
        alpha = 0.3
        action_scale = 0.85
        rate = 0.02 * 1.0
        if deploy_ema_cls is not None:
            ema = deploy_ema_cls(limits, alpha)
        else:
            ema = EmaJointTargets(limits, alpha)
        ema.reset(READY)
        ref_target = READY.copy()
        rng = np.random.default_rng(7)
        for step in range(50):
            raw = rng.uniform(-1.5, 1.5, 7)
            # deploy: raw_act = clip(actor(obs) * action_scale, -1, 1)
            filtered = ema(np.clip(raw * action_scale, -1.0, 1.0))
            ref_target = ref_target + np.clip(filtered - ref_target, -rate, rate)
            out = adapter.to_target(raw, obs={}, now=step * 0.02)
            np.testing.assert_allclose(out, ref_target, atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                adapter.observation_parts(obs_contract={}, now=step * 0.02)["last_action"],
                ema.last_raw,
                atol=0,
            )

    def test_level_offset_is_subtracted_from_output(self) -> None:
        offset = np.full(7, 0.01)
        adapter = self._configure(level_offset=offset.tolist())
        base = self._configure(level_offset=np.zeros(7).tolist())
        for raw in (np.zeros(7), np.ones(7) * 0.4):
            out = adapter.to_target(raw, obs={}, now=0.0)
            out_base = base.to_target(raw, obs={}, now=0.0)
            np.testing.assert_allclose(out, out_base - offset, atol=1e-12)

    def test_reset_clears_ema_and_last_action(self) -> None:
        adapter = self._configure()
        adapter.to_target(np.full(7, 0.8), obs={}, now=0.0)
        self.assertTrue(np.any(adapter.observation_parts(obs_contract={}, now=0.0)["last_action"] != 0))
        adapter.reset()
        np.testing.assert_allclose(
            adapter.observation_parts(obs_contract={}, now=0.0)["last_action"], np.zeros(7)
        )
        out = adapter.to_target(np.zeros(7), obs={}, now=0.0)
        np.testing.assert_allclose(out, READY, atol=1e-9)

    def test_rejects_gripper_actuation_and_bad_width(self) -> None:
        adapter = PingpongActionAdapter()
        actuation8 = ACTUATION7 + (ActuatorSpec("gripper", "gripper", 0, 1, 1),)
        with self.assertRaises(ActionAdapterError):
            adapter.configure(model=None, actuation=actuation8, config={"ready": READY.tolist()})
        adapter = self._configure()
        with self.assertRaises(ActionAdapterError):
            adapter.to_target(np.zeros(8), obs={}, now=0.0)


class RegistrySelectionTest(unittest.TestCase):
    def test_bounce_contract_selects_pingpong_and_vla_selects_absolute(self) -> None:
        registry = default_action_adapter_registry()
        names = [getattr(a, "name", "") for a in registry._adapters]
        self.assertIn("pingpong", names)
        self.assertIn("absolute_actuation", names)
        bounce = {"action": {"bounce_action": [0, 7]}}
        vla = {"action": {"right_arm": [0, 7], "right_grip": [7, 8]}}

        cfg = StationConfig()
        cfg.robot.embodiment = "litearm-pingpong"
        cfg.arms["follower_l"] = ArmConfig(home=READY.tolist())
        adapter = resolve_action_adapter(
            cfg=cfg,
            contract=bounce,
            embodiment="litearm-pingpong",
            action_space="joint",
            actuation=ACTUATION7,
            registry=registry,
            ready=READY,
        )
        self.assertEqual(adapter.name, "pingpong")

        actuation8 = ACTUATION7 + (ActuatorSpec("gripper", "gripper", 0, 1, 1),)
        adapter_vla = resolve_action_adapter(
            cfg=cfg,
            contract=vla,
            embodiment="litearm-pingpong",
            action_space="joint",
            actuation=actuation8,
            registry=registry,
        )
        self.assertEqual(adapter_vla.name, "absolute_actuation")

    def test_explicit_action_adapter_and_config(self) -> None:
        cfg = StationConfig()
        cfg.policy.action_adapter = "absolute_actuation"
        adapter = resolve_action_adapter(
            cfg=cfg,
            contract={"action": {"bounce_action": [0, 7]}},
            embodiment="litearm-pingpong",
            action_space="joint",
            actuation=ACTUATION7,
            ready=READY,
        )
        self.assertEqual(adapter.name, "absolute_actuation")

    def test_legacy_station_fields_migrate_to_pingpong_config(self) -> None:
        cfg = StationConfig()
        cfg.robot.embodiment = "litearm-pingpong"
        cfg.arms["follower_l"] = ArmConfig(home=READY.tolist())
        cfg.station.action_scale = 0.5
        cfg.station.ema_alpha = 0.4
        cfg.station.bounce_span = [0.2] * 7
        adapter = resolve_action_adapter(
            cfg=cfg,
            contract={"action": {"bounce_action": [0, 7]}},
            embodiment="litearm-pingpong",
            action_space="joint",
            actuation=ACTUATION7,
            ready=READY,
        )
        self.assertEqual(adapter.name, "pingpong")
        self.assertAlmostEqual(adapter.action_scale, 0.5)
        self.assertAlmostEqual(adapter.ema_alpha, 0.4)
        np.testing.assert_allclose(adapter.span, np.full(7, 0.2))

    def test_unknown_plugin_lists_available(self) -> None:
        registry = ActionAdapterRegistry([])
        with self.assertRaises(ActionPluginError) as ctx:
            registry.resolve(
                "litearm-pingpong", "joint", name="nope-plugin", actuation=ACTUATION7
            )
        self.assertIn("nope-plugin", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
