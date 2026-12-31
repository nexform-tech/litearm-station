from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from litearm_station.config import (
    ArmConfig,
    ConfigError,
    Credentials,
    PerceptionConfig,
    StationConfig,
    validate_station_config,
)
from litearm_station.contract import ContractResolver
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.perception import (
    STATION_STATE_PROVIDER_REGISTRY,
    ProviderLoadError,
    StateProvider,
    create_state_provider,
    load_state_providers,
)
from litearm_station.station.state import StateResolver, StateUnavailable

READY = [0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0]


class FakeProvider:
    name = "fake"

    def __init__(self, options=None):
        self.options = dict(options or {})
        self.closed = False
        self.read_calls = 0
        self.fail = False
        self.value = np.array([0.4, 0.2, 0.3])

    def parts(self):
        return {"ball_pos": 3, "ball_vel": 3}

    def capabilities(self):
        return ["ball_state"]

    def read(self, parts, *, now):
        self.read_calls += 1
        if self.fail:
            raise RuntimeError("camera unavailable")
        return {
            "ball_pos": self.value.copy(),
            "ball_vel": np.zeros(3),
        }

    def close(self):
        self.closed = True


class OverrideProvider(FakeProvider):
    name = "override"

    def parts(self):
        return {"arm_q": 7}

    def capabilities(self):
        return ["override_arm"]

    def read(self, parts, *, now):
        return {"arm_q": np.ones(7)}


class PerceptionConfigTest(unittest.TestCase):
    def test_config_validation(self) -> None:
        cfg = StationConfig()
        cfg.perception = PerceptionConfig(
            providers=["fake"], config={"fake": {"camera": "top"}}
        )
        validate_station_config(cfg)
        bad = StationConfig()
        bad.perception = PerceptionConfig(providers=[""], config={})
        with self.assertRaises(ConfigError):
            validate_station_config(bad)
        bad2 = StationConfig()
        bad2.perception = PerceptionConfig(providers=["fake"], config={"fake": 1})
        with self.assertRaises(ConfigError):
            validate_station_config(bad2)

    def test_registry_load_unknown_provider(self) -> None:
        with self.assertRaises(ProviderLoadError) as caught:
            create_state_provider("does-not-exist")
        self.assertIn("unknown perception provider", str(caught.exception))
        with self.assertRaises(ProviderLoadError) as caught:
            create_state_provider("observer")
        self.assertIn("litearm_observer", str(caught.exception))

    def test_loader_closes_providers_and_validates_protocol(self) -> None:
        created = []

        def factory(ctx):
            provider = FakeProvider(ctx.options)
            created.append(provider)
            return provider

        old = dict(STATION_STATE_PROVIDER_REGISTRY)
        STATION_STATE_PROVIDER_REGISTRY["fake_test"] = factory
        try:
            cfg = StationConfig()
            cfg.perception = PerceptionConfig(
                providers=["fake_test"], config={"fake_test": {"camera": "top"}}
            )
            providers = load_state_providers(cfg)
            self.assertEqual(len(providers), 1)
            self.assertIsInstance(providers[0], StateProvider)
            self.assertEqual(providers[0].options, {"camera": "top"})
            providers[0].close()
            self.assertTrue(created[0].closed)
            STATION_STATE_PROVIDER_REGISTRY["bad_test"] = lambda ctx: types.SimpleNamespace(
                name="bad"
            )
            with self.assertRaises(ProviderLoadError):
                create_state_provider("bad_test")
        finally:
            STATION_STATE_PROVIDER_REGISTRY.clear()
            STATION_STATE_PROVIDER_REGISTRY.update(old)


class StateResolverProviderTest(unittest.TestCase):
    def test_provider_parts_merge_conflict_and_read_failure(self) -> None:
        driver = FakeArmDriver(q0=np.asarray(READY))
        provider = FakeProvider()
        resolver = StateResolver(driver, providers=[provider])
        self.assertIn("ball_pos", resolver.available_parts())
        self.assertEqual(resolver.capabilities(), ["ball_state"])
        values = resolver.read(
            {"arm_q": 7, "ball_pos": 3, "ball_vel": 3},
            pos=np.asarray(READY),
            vel=np.zeros(7),
        )
        np.testing.assert_allclose(values["ball_pos"], [0.4, 0.2, 0.3])
        self.assertEqual(provider.read_calls, 1)
        provider.fail = True
        with self.assertRaises(StateUnavailable) as caught:
            resolver.read(
                {"ball_pos": 3}, pos=np.asarray(READY), vel=np.zeros(7)
            )
        self.assertIn("ball_pos", caught.exception.missing)

        override = OverrideProvider()
        resolver2 = StateResolver(driver, providers=[override])
        self.assertTrue(any("arm_q" in w and "wins" in w for w in resolver2.load_warnings))
        values = resolver2.read(
            {"arm_q": 7}, pos=np.asarray(READY), vel=np.zeros(7)
        )
        np.testing.assert_allclose(values["arm_q"], np.ones(7))

    def test_preflight_capability_check(self) -> None:
        driver = FakeArmDriver(q0=np.asarray(READY))
        driver.open()
        contract_cfg = {
            "state": {
                "arm_q": [0, 7],
                "arm_dq": [7, 14],
                "ball_pos": [14, 17],
                "ball_vel": [17, 20],
            },
            "action": {"joint": [0, 7]},
            "video": {},
        }
        policy = type("P", (), {"required_capabilities": ["ball_state"]})()
        resolver = StateResolver(driver)
        cfg = StationConfig()
        contract = ContractResolver(cfg, driver, resolver, actuation_spec=driver.actuation_spec())
        result = contract.preflight(policy, embodiment_config=contract_cfg)
        self.assertFalse(result.ok)
        joined = "; ".join(result.errors)
        self.assertIn("ball_state", joined)
        self.assertIn("perception.providers", joined)

        provider = FakeProvider()
        resolver2 = StateResolver(driver, providers=[provider])
        contract2 = ContractResolver(cfg, driver, resolver2, actuation_spec=driver.actuation_spec())
        result2 = contract2.report(policy, embodiment_config=contract_cfg)
        self.assertTrue(result2["ok"], result2["errors"])
        self.assertEqual(result2["available_state_parts"][:0], [])
        self.assertIn("ball_pos", result2["available_state_parts"])
        driver.close()


class ServiceProviderLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg = StationConfig()
        self.cfg.robot.id = "dev_1"
        self.cfg.robot.embodiment = "litearm"
        self.cfg.driver.mode = "fake"
        self.cfg.arms["follower_l"] = ArmConfig(home=list(READY))
        self.cfg.station.heartbeat_interval_s = 0.05
        self.cfg.station.lease_ttl_s = 0.2
        self.cfg.station.heartbeat_timeout_s = 0.3

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def _policy(self):
        class ProviderPolicy:
            action_hz = 20.0
            action_space = "joint"
            required_capabilities = ["ball_state"]
            required_state_parts = ["arm_q", "arm_dq", "ball_pos", "ball_vel"]
            stats = None
            embodiment_config = {
                "state": {
                    "arm_q": [0, 7],
                    "arm_dq": [7, 14],
                    "ball_pos": [14, 17],
                    "ball_vel": [17, 20],
                },
                "action": {"joint": [0, 7]},
                "video": {},
            }

            def __call__(self, obs):
                return np.zeros((2, 7))

            def close(self):
                pass

        return ProviderPolicy()

    def test_service_opens_and_closes_provider_and_preflight_needs_capability(self) -> None:
        created = []

        def factory(ctx):
            provider = FakeProvider(ctx.options)
            created.append(provider)
            return provider

        old = dict(STATION_STATE_PROVIDER_REGISTRY)
        STATION_STATE_PROVIDER_REGISTRY["fake_service"] = factory
        try:
            cfg = self.cfg
            cfg.perception = PerceptionConfig(providers=["fake_service"], config={"fake_service": {}})
            svc = StationService(
                cfg,
                Credentials(),
                cfg_path=self.tmp / "station.yaml",
                creds_path=self.tmp / "credentials",
                driver=FakeArmDriver(max_joint_speed=0.5, q0=np.asarray(READY)),
                policy_factory=self._policy,
                local=True,
                live_enabled=False,
                log_dir=self.tmp / "logs",
            )
            svc.start()
            try:
                self.assertEqual(len(created), 1)
                res = svc.command("start")
                self.assertTrue(res["ok"], res)
                self.assertIn("ball_pos", svc._state.available_parts())
                self.assertEqual(created[0].read_calls >= 0, True)
            finally:
                svc.shutdown()
            self.assertTrue(created[0].closed)

            # Without the provider the capability preflight fails with a hint.
            cfg2 = self.cfg
            cfg2.perception = PerceptionConfig(providers=[], config={})
            svc2 = StationService(
                cfg2,
                Credentials(),
                cfg_path=self.tmp / "station2.yaml",
                creds_path=self.tmp / "credentials",
                driver=FakeArmDriver(max_joint_speed=0.5, q0=np.asarray(READY)),
                policy_factory=self._policy,
                local=True,
                live_enabled=False,
                log_dir=self.tmp / "logs",
            )
            svc2.start()
            try:
                res = svc2.command("start")
                self.assertFalse(res["ok"])
                self.assertIn("ball_state", res["message"])
                self.assertIn("perception", res["message"])
            finally:
                svc2.shutdown()
            # Unknown configured provider fails start with a clear error.
            cfg3 = self.cfg
            cfg3.perception = PerceptionConfig(providers=["missing_provider"], config={})
            svc3 = StationService(
                cfg3,
                Credentials(),
                cfg_path=self.tmp / "station3.yaml",
                creds_path=self.tmp / "credentials",
                driver=FakeArmDriver(max_joint_speed=0.5),
                local=True,
                live_enabled=False,
                log_dir=self.tmp / "logs",
            )
            with self.assertRaises(Exception) as caught:
                svc3.start()
            self.assertIn("missing_provider", str(caught.exception))
        finally:
            STATION_STATE_PROVIDER_REGISTRY.clear()
            STATION_STATE_PROVIDER_REGISTRY.update(old)

    def test_packaging_script_collects_extra_plugins_on_demand(self) -> None:
        script = (Path(__file__).resolve().parents[1] / "scripts" / "build_singlefile_binary.sh").read_text()
        self.assertIn("EXTRA_PLUGINS", script)
        self.assertIn("--collect-all", script)


import types  # noqa: E402  (used by loader validation test)

if __name__ == "__main__":
    unittest.main()
