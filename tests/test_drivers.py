from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import litearm_station.drivers as drivers_mod
from litearm_station.config import (
    ArmConfig,
    ConfigError,
    DriverConfig,
    StationConfig,
    capabilities,
    config_from_dict,
    config_to_dict,
    resolve_driver_plugin,
    save_station_config,
    load_station_config,
)
from litearm_station.drivers import (
    ArmDriver,
    DriverContext,
    DriverError,
    DriverPluginError,
    FakeArmDriver,
    RobotDriver,
    create_driver,
    discover_driver_plugins,
)
from litearm_station.embodiment import (
    EmbodimentDescription,
    GripperSpec,
    JointSpec,
    UnknownEmbodimentError,
    builtin_embodiments,
    get_embodiment,
    litearm_embodiment,
    register_embodiment,
    resolve_embodiment,
    unregister_embodiment,
)
from litearm_station.setup import build_setup_config


class _StubDriver(RobotDriver):
    name = "vendor-arm"

    def __init__(self, *, port: str = "", read_only: bool = False, q0=None) -> None:
        self.port = port
        self.read_only = bool(read_only)
        self._q = np.zeros(4) if q0 is None else np.asarray(q0, dtype=float)
        self._dq = np.zeros(4)
        self._t = 0.0
        self._torque_off = False
        self.closed = False
        self.opened = False

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def state(self):
        return self._t, self._q.copy(), self._dq.copy()

    def command(self, q_target) -> None:
        if self.read_only:
            raise DriverError("read-only")
        self._q = np.asarray(q_target, dtype=float).copy()

    def tick(self) -> None:
        self._t += 0.01

    def ramp_to(self, q_goal, max_vel: float = 0.35, settle_s: float = 0.3) -> None:
        self.command(q_goal)

    def torque_off(self) -> None:
        self._torque_off = True


def _fake_module(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _cfg(**driver_kwargs) -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.embodiment = "litearm"
    cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
    for key, value in driver_kwargs.items():
        setattr(cfg.driver, key, value)
    return cfg


class EmbodimentTest(unittest.TestCase):
    def test_litearm_description_contains_joints_limits_gripper_and_camera_roles(self) -> None:
        desc = get_embodiment("litearm")
        self.assertEqual(desc.id, "litearm")
        self.assertEqual(desc.joint_count, 7)
        self.assertEqual(desc.arm_count, 1)
        self.assertFalse(desc.dual_arm)
        self.assertFalse(desc.has_mobile_base)
        self.assertEqual(desc.action_spaces, ("joint",))
        self.assertIn("overhead", desc.camera_roles)
        self.assertEqual(len(desc.grippers), 1)
        self.assertEqual(desc.grippers[0].dof, 1)
        self.assertTrue(desc.supports_action_space("joint"))
        self.assertFalse(desc.supports_action_space("eef"))
        self.assertEqual(desc.joint_lower[0], -2.827)
        self.assertEqual(desc.joint_upper[0], 2.827)
        self.assertAlmostEqual(desc.dof, 8)
        # alias used by older platform examples
        self.assertIs(get_embodiment("litearm"), desc)

    def test_runtime_home_and_velocity_override(self) -> None:
        home = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        desc = resolve_embodiment("litearm", home=home, max_velocity=0.5)
        self.assertEqual(desc.home, tuple(home))
        self.assertTrue(all(j.velocity == 0.5 for j in desc.joints))
        # generic fallback for unknown custom embodiments
        generic = resolve_embodiment("vendor-custom", joint_count=4, home=[1, 2, 3, 4])
        self.assertEqual(generic.id, "vendor-custom")
        self.assertEqual(generic.joint_count, 4)
        self.assertEqual(generic.home, (1.0, 2.0, 3.0, 4.0))

    def test_description_is_json_serializable_capability_snapshot(self) -> None:
        caps = litearm_embodiment().to_capabilities()
        encoded = json.dumps(caps)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["id"], "litearm")
        self.assertEqual(decoded["joint_count"], 7)
        self.assertEqual(decoded["joint_limits"]["lower"][0], -2.827)
        self.assertEqual(decoded["grippers"][0]["unit"], "m")
        self.assertEqual(decoded["action_spaces"], ["joint"])
        self.assertEqual(decoded["camera_roles"], ["overhead", "wrist", "top"])
        self.assertFalse(decoded["dual_arm"])
        self.assertFalse(decoded["has_mobile_base"])

    def test_register_and_unregister_custom_embodiment(self) -> None:
        custom = EmbodimentDescription(
            id="mobile-dual-arm",
            joints=(JointSpec("left1", -1.0, 1.0), JointSpec("right1", -1.0, 1.0)),
            grippers=(GripperSpec("left_grip", 1), GripperSpec("right_grip", 1)),
            arm_count=2,
            has_mobile_base=True,
            action_spaces=("joint", "eef"),
            camera_roles=("head",),
        )
        register_embodiment(custom)
        self.assertIn("mobile-dual-arm", builtin_embodiments())
        loaded = get_embodiment("mobile-dual-arm")
        self.assertTrue(loaded.dual_arm)
        self.assertTrue(loaded.has_mobile_base)
        self.assertEqual(loaded.dof, 4)
        unregister_embodiment("mobile-dual-arm")
        with self.assertRaises(UnknownEmbodimentError):
            get_embodiment("mobile-dual-arm")

    def test_invalid_descriptions_rejected(self) -> None:
        with self.assertRaises(ValueError):
            JointSpec("j", 1.0, 1.0)
        with self.assertRaises(ValueError):
            GripperSpec("g", dof=0)
        with self.assertRaises(ValueError):
            EmbodimentDescription(id="", joints=(JointSpec("j", -1, 1),))
        with self.assertRaises(ValueError):
            EmbodimentDescription(id="bad-home", joints=(JointSpec("j", -1, 1),), home=(0.0, 1.0))


class DriverInterfaceTest(unittest.TestCase):
    def test_fake_driver_is_robot_driver_and_describes_itself(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.5, read_only=True, embodiment="litearm")
        self.assertIsInstance(driver, RobotDriver)
        self.assertIsInstance(driver, ArmDriver)
        desc = driver.describe()
        self.assertEqual(desc.joint_count, 7)
        self.assertEqual(desc.id, "litearm")
        self.assertTrue(all(j.velocity == 0.5 for j in desc.joints))
        caps = driver.capabilities()
        self.assertEqual(caps["driver"], "fake")
        self.assertTrue(caps["read_only"])
        self.assertEqual(caps["joint_count"], 7)
        self.assertEqual(caps["action_spaces"], ["joint"])

    def test_estop_defaults_to_torque_off(self) -> None:
        driver = FakeArmDriver()
        driver.estop()
        self.assertTrue(driver.torque_is_off)
        stub = _StubDriver()
        stub.estop()
        self.assertTrue(stub._torque_off)

    def test_legacy_arm_driver_subclass_still_works(self) -> None:
        class LegacyArm(ArmDriver):
            name = "legacy"

            def open(self):
                pass

            def close(self):
                pass

            def state(self):
                return 0.0, np.zeros(7), np.zeros(7)

            def command(self, q_target):
                pass

            def tick(self):
                pass

            def ramp_to(self, q_goal, max_vel=0.35, settle_s=0.3):
                pass

            def torque_off(self):
                pass

        legacy = LegacyArm()
        desc = legacy.describe()
        self.assertEqual(desc.id, "legacy")
        self.assertEqual(desc.joint_count, 7)
        self.assertEqual(legacy.capabilities()["driver"], "legacy")



class DriverConfigTest(unittest.TestCase):
    def test_legacy_driver_section_still_parses(self) -> None:
        data = {
            "version": 1,
            "driver": {"backend": "litearm", "mode": "real", "realtime": True},
        }
        cfg = config_from_dict(data)
        self.assertEqual(cfg.driver.plugin, "")
        self.assertEqual(cfg.driver.config, {})
        self.assertEqual(cfg.driver.mode, "real")
        self.assertTrue(cfg.driver.realtime)
        self.assertEqual(resolve_driver_plugin(cfg.driver), "litearm")
        caps = capabilities(cfg)
        self.assertEqual(caps["driver"], "litearm")
        self.assertEqual(caps["driver_mode"], "real")
        self.assertEqual(caps["driver_plugin"], "litearm")

    def test_legacy_fake_mode_resolves_to_fake_plugin(self) -> None:
        cfg = config_from_dict({"version": 1, "driver": {"mode": "fake"}})
        self.assertEqual(resolve_driver_plugin(cfg.driver), "fake")

    def test_plugin_name_and_config_parse_and_round_trip(self) -> None:
        data = {
            "version": 1,
            "driver": {"plugin": "vendor-arm", "config": {"port": "/dev/ttyUSB0", "baud": 115200}},
        }
        cfg = config_from_dict(data)
        self.assertEqual(cfg.driver.plugin, "vendor-arm")
        self.assertEqual(cfg.driver.config["baud"], 115200)
        self.assertEqual(resolve_driver_plugin(cfg.driver), "vendor-arm")
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "station.yaml"
            save_station_config(cfg, path)
            loaded = load_station_config(path)
            self.assertEqual(loaded.driver.plugin, "vendor-arm")
            self.assertEqual(loaded.driver.config, {"port": "/dev/ttyUSB0", "baud": 115200})

    def test_validation_errors(self) -> None:
        bad_config = config_to_dict(StationConfig())
        bad_config["driver"]["config"] = ["not", "a", "mapping"]
        with self.assertRaises(ConfigError):
            config_from_dict(bad_config)

        bad_plugin_type = config_to_dict(StationConfig())
        bad_plugin_type["driver"]["plugin"] = 123
        with self.assertRaises(ConfigError):
            config_from_dict(bad_plugin_type)

    def test_explicit_driver_mode_in_setup_clears_plugin_override(self) -> None:
        existing = _cfg(plugin="vendor-arm")
        cfg = build_setup_config(existing, driver_mode="fake")
        self.assertEqual(cfg.driver.plugin, "")
        self.assertEqual(cfg.driver.mode, "fake")


class BuiltinDriverFactoryTest(unittest.TestCase):
    def test_fake_plugin_uses_config_over_legacy(self) -> None:
        cfg = _cfg(plugin="fake", config={"q0": [0.5] * 7, "embodiment": "fake-7dof"})
        driver = create_driver(cfg, read_only=True)
        self.assertIsInstance(driver, FakeArmDriver)
        self.assertTrue(driver.read_only)
        _, q, _ = driver.state()
        np.testing.assert_allclose(q, [0.5] * 7)
        self.assertEqual(driver.describe().id, "fake-7dof")
        with self.assertRaises(DriverError):
            driver.command(np.zeros(7))

    def test_legacy_fake_mode_creates_fake_driver(self) -> None:
        cfg = _cfg(mode="fake")
        driver = create_driver(cfg)
        self.assertIsInstance(driver, FakeArmDriver)
        self.assertFalse(driver.read_only)

    def test_unknown_builtin_option_rejected(self) -> None:
        cfg = _cfg(plugin="fake", config={"typo_option": 1})
        with self.assertRaises(DriverPluginError) as ctx:
            create_driver(cfg)
        self.assertIn("typo_option", str(ctx.exception))



class PluginLoadingTest(unittest.TestCase):
    def test_success_factory_receives_options_and_context(self) -> None:
        seen: list[DriverContext] = []

        def factory(ctx: DriverContext) -> RobotDriver:
            seen.append(ctx)
            return _StubDriver(port=ctx.option("port", ""), read_only=ctx.read_only)

        cfg = _cfg(plugin="vendor-arm", config={"port": "/dev/ttyVendor"})
        module = _fake_module("vendor_pkg", create=factory)
        with mock.patch.dict(sys.modules, {"vendor_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-arm": "vendor_pkg:create"},
        ):
            driver = create_driver(cfg)
        self.assertIsInstance(driver, _StubDriver)
        self.assertEqual(driver.port, "/dev/ttyVendor")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].plugin, "vendor-arm")
        self.assertEqual(seen[0].options, {"port": "/dev/ttyVendor"})
        self.assertFalse(seen[0].read_only)
        np.testing.assert_allclose(seen[0].home, cfg.arms["follower_l"].home)
        self.assertEqual(driver.describe().id, "vendor-arm")

    def test_success_class_target(self) -> None:
        class VendorDriver(_StubDriver):
            def __init__(self, *, port: str = "", read_only: bool = False) -> None:
                super().__init__(port=port, read_only=read_only)

        cfg = _cfg(plugin="vendor-cls", config={"port": "/dev/ttyC"})
        module = _fake_module("vendor_cls_pkg", create=VendorDriver)
        with mock.patch.dict(sys.modules, {"vendor_cls_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-cls": "vendor_cls_pkg:create"},
        ):
            driver = create_driver(cfg, read_only=True)
        self.assertIsInstance(driver, VendorDriver)
        self.assertEqual(driver.port, "/dev/ttyC")
        self.assertTrue(driver.read_only)

    def test_unknown_plugin_fails_with_available_list(self) -> None:
        cfg = _cfg(plugin="does-not-exist")
        with mock.patch.object(drivers_mod, "DRIVER_PLUGIN_REGISTRY", {}):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        message = str(ctx.exception)
        self.assertIn("does-not-exist", message)
        self.assertIn("fake", message)

    def test_missing_dependency_on_plugin_import(self) -> None:
        cfg = _cfg(plugin="vendor-sdk")
        with mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-sdk": "vendor_sdk:create"},
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("vendor-sdk", str(ctx.exception))
        self.assertIn("missing a dependency", str(ctx.exception))
        self.assertIn("vendor_sdk", str(ctx.exception))

    def test_missing_dependency_raised_by_factory(self) -> None:
        def factory(ctx: DriverContext) -> RobotDriver:
            raise ModuleNotFoundError("No module named 'xyz_vendor'")

        cfg = _cfg(plugin="vendor-import")
        module = _fake_module("vendor_import_pkg", create=factory)
        with mock.patch.dict(sys.modules, {"vendor_import_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-import": "vendor_import_pkg:create"},
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("missing a dependency", str(ctx.exception))

    def test_factory_failure_and_wrong_return_type(self) -> None:
        def boom(ctx: DriverContext):
            raise RuntimeError("boom")

        cfg = _cfg(plugin="vendor-boom")
        module = _fake_module("vendor_boom_pkg", create=boom)
        with mock.patch.dict(sys.modules, {"vendor_boom_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-boom": "vendor_boom_pkg:create"},
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("vendor-boom", str(ctx.exception))
        self.assertIn("boom", str(ctx.exception))

        cfg2 = _cfg(plugin="vendor-wrong")
        wrong = _fake_module("vendor_wrong_pkg", create=lambda ctx: object())
        with mock.patch.dict(sys.modules, {"vendor_wrong_pkg": wrong}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-wrong": "vendor_wrong_pkg:create"},
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg2)
        self.assertIn("expected RobotDriver", str(ctx.exception))

    def test_read_only_requested_but_plugin_ignores_it_is_refused(self) -> None:
        def factory(ctx: DriverContext) -> RobotDriver:
            return _StubDriver(read_only=False)

        cfg = _cfg(plugin="vendor-writable")
        module = _fake_module("vendor_writable_pkg", create=factory)
        with mock.patch.dict(sys.modules, {"vendor_writable_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-writable": "vendor_writable_pkg:create"},
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg, read_only=True)
        self.assertIn("read-only", str(ctx.exception))

    def test_builtin_names_cannot_be_overridden_by_registry(self) -> None:
        module = _fake_module("vendor_override_pkg", create=lambda ctx: _StubDriver())
        with mock.patch.dict(sys.modules, {"vendor_override_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"fake": "vendor_override_pkg:create"},
        ):
            plugins = discover_driver_plugins()
            self.assertEqual(plugins["fake"], "builtin")
            self.assertIn("fake", plugins)
            driver = create_driver(_cfg(mode="fake"))
            self.assertIsInstance(driver, FakeArmDriver)

    def test_registered_target_not_callable(self) -> None:
        cfg = _cfg(plugin="vendor-noncallable")
        module = _fake_module("vendor_noncallable_pkg", create=42)
        with mock.patch.dict(sys.modules, {"vendor_noncallable_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-noncallable": "vendor_noncallable_pkg:create"},
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("not callable", str(ctx.exception))

    def test_driver_error_from_plugin_factory_propagates(self) -> None:
        def factory(ctx: DriverContext):
            raise DriverError("device not connected")

        cfg = _cfg(plugin="vendor-hw")
        module = _fake_module("vendor_hw_pkg", create=factory)
        with mock.patch.dict(sys.modules, {"vendor_hw_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-hw": "vendor_hw_pkg:create"},
        ):
            with self.assertRaises(DriverError) as ctx:
                create_driver(cfg)
        self.assertNotIsInstance(ctx.exception, DriverPluginError)
        self.assertIn("device not connected", str(ctx.exception))

    def test_discover_lists_only_importable_registered_plugins(self) -> None:
        module = _fake_module("vendor_listed_pkg", create=lambda ctx: _StubDriver())
        with mock.patch.dict(sys.modules, {"vendor_listed_pkg": module}), mock.patch.object(
            drivers_mod,
            "DRIVER_PLUGIN_REGISTRY",
            {"vendor-listed": "vendor_listed_pkg:create", "vendor-missing": "vendor_missing_pkg:create"},
        ):
            plugins = discover_driver_plugins()
        self.assertEqual(plugins["fake"], "builtin")
        self.assertEqual(plugins["vendor-listed"], "module:vendor_listed_pkg:create")
        self.assertNotIn("vendor-missing", plugins)


if __name__ == "__main__":
    unittest.main()
