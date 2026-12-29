from __future__ import annotations

import json
import tempfile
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
from litearm_station.drivers.litearm import LitearmArmDriver
from litearm_station.embodiment import (
    EmbodimentDescription,
    GripperSpec,
    JointSpec,
    UnknownEmbodimentError,
    builtin_embodiments,
    get_embodiment,
    litearm_pingpong_embodiment,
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


class _FakeEntryPoint:
    def __init__(self, name: str, target=None, error: Exception | None = None) -> None:
        self.name = name
        self.value = f"vendor_pkg:create_{name.replace('-', '_')}"
        self._target = target
        self._error = error

    def load(self):
        if self._error is not None:
            raise self._error
        return self._target


def _cfg(**driver_kwargs) -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.embodiment = "litearm-pingpong"
    cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
    for key, value in driver_kwargs.items():
        setattr(cfg.driver, key, value)
    return cfg


class EmbodimentTest(unittest.TestCase):
    def test_litearm_description_contains_joints_limits_gripper_and_camera_roles(self) -> None:
        desc = get_embodiment("litearm-pingpong")
        self.assertEqual(desc.id, "litearm-pingpong")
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
        desc = resolve_embodiment("litearm-pingpong", home=home, max_velocity=0.5)
        self.assertEqual(desc.home, tuple(home))
        self.assertTrue(all(j.velocity == 0.5 for j in desc.joints))
        # generic fallback for unknown custom embodiments
        generic = resolve_embodiment("vendor-custom", joint_count=4, home=[1, 2, 3, 4])
        self.assertEqual(generic.id, "vendor-custom")
        self.assertEqual(generic.joint_count, 4)
        self.assertEqual(generic.home, (1.0, 2.0, 3.0, 4.0))

    def test_description_is_json_serializable_capability_snapshot(self) -> None:
        caps = litearm_pingpong_embodiment().to_capabilities()
        encoded = json.dumps(caps)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["id"], "litearm-pingpong")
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
        driver = FakeArmDriver(max_joint_speed=0.5, read_only=True, embodiment="litearm-pingpong")
        self.assertIsInstance(driver, RobotDriver)
        self.assertIsInstance(driver, ArmDriver)
        desc = driver.describe()
        self.assertEqual(desc.joint_count, 7)
        self.assertEqual(desc.id, "litearm-pingpong")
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

    def test_litearm_driver_describe_uses_embodiment_and_home(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            project = Path(raw) / "fake-project"
            (project / "real").mkdir(parents=True)
            (project / "real" / "litearm_driver.py").touch()
            home = [0.1] * 7
            driver = LitearmArmDriver(
                mode="mujoco",
                home=home,
                max_joint_speed=0.75,
                project_dir=project,
                embodiment="litearm-pingpong",
            )
            desc = driver.describe()
            self.assertEqual(desc.id, "litearm-pingpong")
            self.assertEqual(desc.joint_count, 7)
            self.assertEqual(desc.home, tuple(home))
            self.assertEqual(desc.joints[0].velocity, 0.75)


class DriverConfigTest(unittest.TestCase):
    def test_legacy_driver_section_still_parses(self) -> None:
        data = {
            "version": 1,
            "driver": {"backend": "litearm", "mode": "mujoco", "project_dir": "/tmp/p", "realtime": True},
        }
        cfg = config_from_dict(data)
        self.assertEqual(cfg.driver.plugin, "")
        self.assertEqual(cfg.driver.config, {})
        self.assertEqual(cfg.driver.mode, "mujoco")
        self.assertTrue(cfg.driver.realtime)
        self.assertEqual(resolve_driver_plugin(cfg.driver), "litearm")
        caps = capabilities(cfg)
        self.assertEqual(caps["driver"], "litearm")
        self.assertEqual(caps["driver_mode"], "mujoco")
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

        bad_legacy_mode = config_to_dict(StationConfig())
        bad_legacy_mode["driver"]["mode"] = "bogus"
        with self.assertRaises(ConfigError):
            config_from_dict(bad_legacy_mode)

        bad_plugin_mode = config_to_dict(StationConfig())
        bad_plugin_mode["driver"]["plugin"] = "litearm"
        bad_plugin_mode["driver"]["config"] = {"mode": "bogus"}
        with self.assertRaises(ConfigError):
            config_from_dict(bad_plugin_mode)

        bad_plugin_type = config_to_dict(StationConfig())
        bad_plugin_type["driver"]["plugin"] = 123
        with self.assertRaises(ConfigError):
            config_from_dict(bad_plugin_type)

    def test_explicit_driver_mode_in_setup_clears_plugin_override(self) -> None:
        existing = _cfg(plugin="vendor-arm")
        cfg = build_setup_config(existing, driver_mode="fake")
        self.assertEqual(cfg.driver.plugin, "")
        self.assertEqual(cfg.driver.mode, "fake")
        cfg2 = build_setup_config(existing, project_dir="/tmp/x")
        self.assertEqual(cfg2.driver.plugin, "vendor-arm")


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

    def test_mujoco_plugin_alias_selects_litearm_mujoco(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            project = Path(raw) / "fake-project"
            (project / "real").mkdir(parents=True)
            (project / "real" / "litearm_driver.py").touch()
            cfg = _cfg(
                plugin="mujoco",
                config={"project_dir": str(project), "realtime": True},
            )
            driver = create_driver(cfg, read_only=True)
            self.assertIsInstance(driver, LitearmArmDriver)
            self.assertEqual(driver.mode, "mujoco")
            self.assertTrue(driver.realtime)
            self.assertTrue(driver.read_only)
            self.assertEqual(driver.describe().id, "litearm-pingpong")

    def test_litearm_plugin_config_mode_overrides_legacy_mode(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            project = Path(raw) / "fake-project"
            (project / "real").mkdir(parents=True)
            (project / "real" / "litearm_driver.py").touch()
            cfg = _cfg(plugin="litearm", mode="mujoco", config={"mode": "real", "project_dir": str(project)})
            driver = create_driver(cfg)
            self.assertEqual(driver.mode, "real")


class PluginLoadingTest(unittest.TestCase):
    def test_success_factory_receives_options_and_context(self) -> None:
        seen: list[DriverContext] = []

        def factory(ctx: DriverContext) -> RobotDriver:
            seen.append(ctx)
            return _StubDriver(port=ctx.option("port", ""), read_only=ctx.read_only)

        cfg = _cfg(plugin="vendor-arm", config={"port": "/dev/ttyVendor"})
        with mock.patch.object(
            drivers_mod, "driver_entry_points", return_value=[_FakeEntryPoint("vendor-arm", factory)]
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

    def test_success_class_entry_point(self) -> None:
        class VendorDriver(_StubDriver):
            def __init__(self, *, port: str = "", read_only: bool = False) -> None:
                super().__init__(port=port, read_only=read_only)

        cfg = _cfg(plugin="vendor-cls", config={"port": "/dev/ttyC"})
        with mock.patch.object(
            drivers_mod, "driver_entry_points", return_value=[_FakeEntryPoint("vendor-cls", VendorDriver)]
        ):
            driver = create_driver(cfg, read_only=True)
        self.assertIsInstance(driver, VendorDriver)
        self.assertEqual(driver.port, "/dev/ttyC")
        self.assertTrue(driver.read_only)

    def test_unknown_plugin_fails_with_available_list(self) -> None:
        cfg = _cfg(plugin="does-not-exist")
        with mock.patch.object(drivers_mod, "driver_entry_points", return_value=[]):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        message = str(ctx.exception)
        self.assertIn("does-not-exist", message)
        self.assertIn("fake", message)
        self.assertIn("litearm", message)

    def test_missing_dependency_on_entry_point_load(self) -> None:
        ep = _FakeEntryPoint("vendor-sdk", error=ImportError("No module named 'vendor_sdk'"))
        cfg = _cfg(plugin="vendor-sdk")
        with mock.patch.object(drivers_mod, "driver_entry_points", return_value=[ep]):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("vendor-sdk", str(ctx.exception))
        self.assertIn("missing a dependency", str(ctx.exception))
        self.assertIn("vendor_sdk", str(ctx.exception))

    def test_missing_dependency_raised_by_factory(self) -> None:
        def factory(ctx: DriverContext) -> RobotDriver:
            raise ModuleNotFoundError("No module named 'xyz_vendor'")

        cfg = _cfg(plugin="vendor-import")
        with mock.patch.object(
            drivers_mod, "driver_entry_points", return_value=[_FakeEntryPoint("vendor-import", factory)]
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("missing a dependency", str(ctx.exception))

    def test_factory_failure_and_wrong_return_type(self) -> None:
        def boom(ctx: DriverContext):
            raise RuntimeError("boom")

        cfg = _cfg(plugin="vendor-boom")
        with mock.patch.object(
            drivers_mod, "driver_entry_points", return_value=[_FakeEntryPoint("vendor-boom", boom)]
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("vendor-boom", str(ctx.exception))
        self.assertIn("boom", str(ctx.exception))

        cfg2 = _cfg(plugin="vendor-wrong")
        with mock.patch.object(
            drivers_mod,
            "driver_entry_points",
            return_value=[_FakeEntryPoint("vendor-wrong", lambda ctx: object())],
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg2)
        self.assertIn("expected RobotDriver", str(ctx.exception))

    def test_read_only_requested_but_plugin_ignores_it_is_refused(self) -> None:
        def factory(ctx: DriverContext) -> RobotDriver:
            return _StubDriver(read_only=False)

        cfg = _cfg(plugin="vendor-writable")
        with mock.patch.object(
            drivers_mod,
            "driver_entry_points",
            return_value=[_FakeEntryPoint("vendor-writable", factory)],
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg, read_only=True)
        self.assertIn("read-only", str(ctx.exception))

    def test_builtin_names_cannot_be_overridden_by_entry_point(self) -> None:
        ep = _FakeEntryPoint("fake", lambda ctx: _StubDriver())
        with mock.patch.object(drivers_mod, "driver_entry_points", return_value=[ep]):
            plugins = discover_driver_plugins()
            self.assertEqual(plugins["fake"], "builtin")
            self.assertIn("fake", plugins)
            driver = create_driver(_cfg(mode="fake"))
            self.assertIsInstance(driver, FakeArmDriver)

    def test_entry_point_not_callable(self) -> None:
        cfg = _cfg(plugin="vendor-noncallable")
        with mock.patch.object(
            drivers_mod,
            "driver_entry_points",
            return_value=[_FakeEntryPoint("vendor-noncallable", 42)],
        ):
            with self.assertRaises(DriverPluginError) as ctx:
                create_driver(cfg)
        self.assertIn("not callable", str(ctx.exception))

    def test_driver_error_from_plugin_factory_propagates(self) -> None:
        def factory(ctx: DriverContext):
            raise DriverError("device not connected")

        cfg = _cfg(plugin="vendor-hw")
        with mock.patch.object(
            drivers_mod, "driver_entry_points", return_value=[_FakeEntryPoint("vendor-hw", factory)]
        ):
            with self.assertRaises(DriverError) as ctx:
                create_driver(cfg)
        self.assertNotIsInstance(ctx.exception, DriverPluginError)
        self.assertIn("device not connected", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
