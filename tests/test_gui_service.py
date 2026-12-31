from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from litearm_station.config import (
    ArmConfig,
    CameraConfig,
    Credentials,
    StationConfig,
    load_station_config,
    save_station_config,
)
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.platform_client import PlatformApiError
from litearm_station.station.errors import RunnerError


class FakePlatformClient:
    def __init__(self) -> None:
        self.devices: dict[str, dict] = {}
        self.heartbeats: list[str | None] = []
        self.lease_session: str | None = None
        self.released: list[str] = []
        self.fail_heartbeat: Exception | None = None
        self.register_calls = 0
        self.register_keys: list[str | None] = []

    def register_device(self, serial, *, name=None, model=None, firmware_version=None,
                        sdk_version=None, capabilities=None, idempotency_key=None):
        self.register_calls += 1
        self.register_keys.append(idempotency_key)
        existing = next((d for d in self.devices.values() if d["serial"] == serial), None)
        device = existing or {"id": f"dev_{len(self.devices) + 1}", "serial": serial, "status": "OFFLINE"}
        device.update({"name": name or serial, "capabilities": capabilities})
        self.devices[device["id"]] = device
        return dict(device)

    def acquire_lease(self, device_id, session_id, *, ttl_seconds=None):
        if self.lease_session and self.lease_session != session_id:
            raise PlatformApiError(409, "conflict", "Device is controlled by another session")
        self.lease_session = session_id
        return {"device_id": device_id, "session_id": session_id}

    def heartbeat(self, device_id, *, status=None, firmware_version=None, sdk_version=None, capabilities=None):
        if self.fail_heartbeat is not None:
            raise self.fail_heartbeat
        self.heartbeats.append(status)
        return {"id": device_id, "status": status}

    def release_lease(self, device_id, session_id):
        self.released.append(session_id)
        if self.lease_session == session_id:
            self.lease_session = None
        return {"device_id": device_id, "session_id": session_id, "released": True}

    def me(self):
        return {"tenant": {"slug": "demo"}, "key": {"prefix": "lta_xxx", "scopes": ["devices:read"]}}

    def all_devices(self, *, limit=100):
        return list(self.devices.values())

    def get_device(self, device_id):
        device = self.devices.get(device_id)
        if device is None:
            raise PlatformApiError(404, "not_found", f"device {device_id} not found")
        return dict(device)


def make_cfg() -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.name = "Test Arm"
    cfg.arms["follower_l"] = ArmConfig(
        port="/dev/ttyACM0", home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0]
    )
    cfg.driver.mode = "fake"
    cfg.station.control_hz = 50.0
    cfg.station.max_speed = 0.5
    cfg.station.heartbeat_interval_s = 0.05
    cfg.station.lease_ttl_s = 0.2
    cfg.station.heartbeat_timeout_s = 0.3
    cfg.cameras["overhead"] = CameraConfig(device="", role="overhead")
    return cfg


class ServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg = make_cfg()
        self.creds = Credentials(api_key="lta_key", api_url="https://platform.test")

    def tearDown(self) -> None:
        if self._old_home is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old_home
        self._tmp.cleanup()

    def _service(self, **kwargs) -> StationService:
        client = kwargs.pop("client", None) or FakePlatformClient()
        driver = kwargs.pop("driver", None) or FakeArmDriver(max_joint_speed=0.5)
        kwargs.setdefault("policy_factory", lambda: (lambda obs: np.zeros(7)))
        return StationService(
            self.cfg,
            self.creds,
            cfg_path=self.tmp / "station.yaml",
            creds_path=self.tmp / "credentials",
            client=client,
            driver=driver,
            **kwargs,
        )

    def test_start_stop_home_reset_estop_and_snapshot(self) -> None:
        client = FakePlatformClient()
        driver = FakeArmDriver(max_joint_speed=0.5)
        svc = self._service(client=client, driver=driver)
        svc.start()
        try:
            snap = svc.snapshot()
            self.assertEqual(snap["t"], "state")
            self.assertEqual(snap["station"]["state"], "idle")
            self.assertEqual(len(snap["station"]["q"]), 7)
            self.assertEqual(len(snap["station"]["limits"]["span"]), 7)
            self.assertTrue(snap["platform"]["online"])
            self.assertEqual(snap["platform"]["serial"], "LA4-A-001")
            self.assertTrue(snap["platform"]["lease_expires_at"].endswith("Z"))
            self.assertEqual(snap["cameras"], ["overhead"])

            res = svc.command("start")
            self.assertTrue(res["ok"], res)
            time.sleep(0.15)
            self.assertEqual(svc.snapshot()["station"]["state"], "running")
            self.assertGreater(svc.snapshot()["station"]["ticks"], 0)
            self.assertGreater(len(driver.commands), 0)

            res = svc.command("stop")
            self.assertTrue(res["ok"], res)
            self.assertEqual(svc.snapshot()["station"]["state"], "safe_stop")
            self.assertIn("safe_stop", svc.snapshot()["station"]["state"])

            self.assertTrue(svc.command("home")["ok"])
            self.assertEqual(svc.snapshot()["station"]["state"], "idle")
            self.assertTrue(svc.command("reset")["ok"])
            self.assertTrue(svc.command("start")["ok"])
            time.sleep(0.1)
            self.assertTrue(svc.command("estop")["ok"])
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "safe_stop")
            self.assertIn("estop", snap["station"]["reason"])
        finally:
            result = svc.shutdown()
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("BUSY", client.heartbeats)
        self.assertEqual(client.heartbeats[-1], "OFFLINE")
        self.assertIsNone(client.lease_session)
        self.assertEqual(len(client.released), 1)

    def test_unknown_action_raises(self) -> None:
        svc = self._service()
        svc.start()
        try:
            with self.assertRaises(ValueError):
                svc.command("dance")
        finally:
            svc.shutdown()

    def test_dry_run_rejects_motion_but_reads_joints(self) -> None:
        driver = FakeArmDriver(read_only=True)
        svc = self._service(driver=driver, dry_run=True)
        svc.start()
        try:
            time.sleep(0.1)
            for action in ("start", "stop", "home", "reset"):
                res = svc.command(action)
                self.assertFalse(res["ok"], action)
                self.assertIn("dry-run", res["message"])
            self.assertEqual(driver.commands, [])
            snap = svc.snapshot()
            self.assertTrue(snap["station"]["dry_run"])
            self.assertTrue(snap["station"]["driver"]["read_only"])
            self.assertFalse(snap["platform"]["online"])
        finally:
            svc.shutdown()

    def test_local_mode_works_without_platform(self) -> None:
        cfg = make_cfg()
        cfg.robot.id = ""
        creds = Credentials()
        driver = FakeArmDriver(max_joint_speed=0.5)
        svc = StationService(
            cfg, creds, dry_run=False, local=True, driver=driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
        )
        svc.start()
        try:
            self.assertTrue(svc.command("start")["ok"])
            snap = svc.snapshot()
            self.assertTrue(snap["platform"]["local"])
            self.assertFalse(snap["platform"]["online"])
            self.assertEqual(snap["platform"]["last_error"], "local mode")
        finally:
            svc.shutdown()

    def test_non_fake_driver_requires_platform_unless_local(self) -> None:
        cfg = make_cfg()
        cfg.driver.mode = "real"
        creds = Credentials()
        svc = StationService(cfg, creds, driver=FakeArmDriver())
        with self.assertRaises(RunnerError):
            svc.start()

    def test_disconnect_triggers_safe_stop(self) -> None:
        client = FakePlatformClient()
        original = client.heartbeat
        calls = {"n": 0}

        def heartbeat(device_id, **kwargs):
            calls["n"] += 1
            if calls["n"] > 1:
                raise PlatformApiError(500, "server_error", "boom")
            return original(device_id, **kwargs)

        client.heartbeat = heartbeat  # type: ignore[method-assign]
        svc = self._service(client=client)
        svc.start(autostart=True)
        try:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                if svc.snapshot()["station"]["state"] == "safe_stop":
                    break
                time.sleep(0.05)
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "safe_stop")
            self.assertIn("disconnect", snap["station"]["reason"])
            self.assertFalse(snap["platform"]["online"])
        finally:
            svc.shutdown()

    def test_driver_fault_triggers_safe_stop(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.5)
        svc = self._service(driver=driver)
        svc.start(autostart=True)
        try:
            time.sleep(0.05)
            driver.set_fault("encoder lost")
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if svc.snapshot()["station"]["state"] != "running":
                    break
                time.sleep(0.02)
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["driver"]["fault"], "encoder lost")
            self.assertIn("fault", snap["station"]["reason"])
        finally:
            svc.shutdown()

    def test_watchdog_timeout_safe_stops(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.5)
        svc = self._service(driver=driver)
        # Control period (1/50s) > watchdog timeout, so the next tick trips the watchdog.
        svc.cfg.station.watchdog_timeout_s = 0.001
        svc.start(autostart=True)
        try:
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if svc.snapshot()["station"]["state"] == "safe_stop":
                    break
                time.sleep(0.02)
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "safe_stop")
            self.assertIn("watchdog", snap["station"]["reason"])
        finally:
            svc.shutdown()

    def test_config_update_validates_and_preserves_fields(self) -> None:
        cfg_path = self.tmp / "station.yaml"
        save_station_config(self.cfg, cfg_path)
        svc = self._service()
        svc.start()
        try:
            res = svc.config_update({"station": {"max_speed": 0.7}})
            self.assertTrue(res["saved"])
            self.assertEqual(svc.cfg.station.max_speed, 0.7)
            self.assertEqual(svc.cfg.robot.serial, "LA4-A-001")
            saved = load_station_config(cfg_path)
            self.assertEqual(saved.station.max_speed, 0.7)
            self.assertEqual(saved.arms["follower_l"].port, "/dev/ttyACM0")
            with self.assertRaises(Exception):
                svc.config_update({"station": {"max_speed": 5.0}})
            self.assertEqual(svc.cfg.station.max_speed, 0.7)
            got = svc.config_get()
            self.assertNotIn("api_key_value", str(got))
            self.assertEqual(got["credentials"]["api_key"], "***")
        finally:
            svc.shutdown()

    def test_auth_status_and_login(self) -> None:
        svc = self._service()
        svc._platform_client = lambda: FakePlatformClient()  # type: ignore[method-assign]
        status = svc.auth_status()
        self.assertTrue(status["configured"])
        self.assertEqual(status["api_key"], "***")
        self.assertEqual(status["tenant"]["slug"], "demo")
        from unittest.mock import patch

        with patch("litearm_station.gui.service.PlatformClient", lambda *a, **k: FakePlatformClient()):
            res = svc.auth_login(api_key="lta_new_key_value_1234567890", api_url="https://new.test")
        self.assertEqual(res["tenant"]["slug"], "demo")
        self.assertEqual(svc.creds.api_key, "lta_new_key_value_1234567890")
        self.assertTrue((self.tmp / "credentials").exists())
        # The new key must be redacted from logs.
        svc.log.log("info", "test", "key is lta_new_key_value_1234567890")
        entries = svc.log.query(limit=1)
        self.assertNotIn("lta_new_key_value_1234567890", entries[-1]["message"])

    def test_export_and_log_query(self) -> None:
        svc = self._service()
        svc.log.log("info", "station", "hello world")
        svc.log.log("error", "station", "boom")
        csv = svc.export({"format": "csv", "source": "logs", "name": "out.csv"})
        self.assertTrue(Path(csv["path"]).exists())
        self.assertIn("boom", Path(csv["path"]).read_text(encoding="utf-8"))
        jsonl = svc.export({"format": "jsonl", "source": "logs"})
        self.assertIn("hello world", Path(jsonl["path"]).read_text(encoding="utf-8"))
        errors = svc.log.query(limit=10, level="error")
        self.assertEqual([e["message"] for e in errors], ["boom"])

    def test_bind_device_restarts_and_checks_consistency(self) -> None:
        cfg_path = self.tmp / "station.yaml"
        save_station_config(self.cfg, cfg_path)
        client = FakePlatformClient()
        client.devices["dev_1"] = {"id": "dev_1", "serial": "LA4-A-001", "name": "Test Arm", "model": "LiteArm V4"}
        client.devices["dev_2"] = {"id": "dev_2", "serial": "LA4-B-002", "name": "Second Arm", "model": "LiteArm V4"}
        svc = self._service(client=client)
        svc.start()
        try:
            status = svc.current_device_status()
            self.assertTrue(status["checked"])
            self.assertTrue(status["consistent"], status)
            self.assertEqual(status["warnings"], [])

            res = svc.bind_device("dev_2")
            self.assertTrue(res["ok"], res)
            self.assertEqual(client.register_calls, 0)
            self.assertTrue(res["restarted"])
            self.assertEqual(svc.cfg.robot.id, "dev_2")
            self.assertEqual(svc.cfg.robot.serial, "LA4-B-002")
            self.assertEqual(svc.cfg.robot.name, "Second Arm")
            saved = load_station_config(cfg_path)
            self.assertEqual(saved.robot.id, "dev_2")
            snap = svc.snapshot()
            self.assertEqual(snap["platform"]["device_id"], "dev_2")
            self.assertEqual(snap["platform"]["serial"], "LA4-B-002")
            self.assertEqual(snap["platform"]["name"], "Second Arm")
            self.assertEqual(snap["platform"]["model"], "LiteArm V4")
            self.assertTrue(snap["platform"]["online"])

            # Platform record drift is reported as a warning.
            client.devices["dev_2"]["serial"] = "LA4-B-999"
            drift = svc.current_device_status()
            self.assertFalse(drift["consistent"])
            self.assertTrue(any("serial mismatch" in w for w in drift["warnings"]))

            # Missing device (404) is reported instead of raising.
            del client.devices["dev_2"]
            missing = svc.current_device_status()
            self.assertFalse(missing["consistent"])
            self.assertTrue(any("404" in w for w in missing["warnings"]))
        finally:
            svc.shutdown()

    def test_current_device_status_without_binding(self) -> None:
        self.cfg.robot.id = ""
        svc = self._service()
        status = svc.current_device_status()
        self.assertFalse(status["consistent"])
        self.assertTrue(status["warnings"])

    def test_register_setup_saves_and_registers(self) -> None:
        cfg_path = self.tmp / "station.yaml"
        from unittest.mock import patch

        svc = self._service()
        fake = FakePlatformClient()
        svc.client = fake
        with patch("litearm_station.setup.PlatformClient", lambda *a, **k: fake):
            res = svc.register_setup({
                "serial": "LA4-N-001", "name": "New Arm", "driver_mode": "fake", "port": "/dev/ttyACM0",
            })
        self.assertEqual(res["device"]["id"], "dev_1")
        self.assertEqual(fake.register_calls, 1)
        self.assertEqual(fake.register_keys, [None])
        self.assertTrue(cfg_path.exists())
        saved = load_station_config(cfg_path)
        self.assertEqual(saved.robot.serial, "LA4-N-001")
        self.assertEqual(saved.robot.id, "dev_1")
        svc.shutdown()

    def test_home_opens_arm_without_policy_model(self) -> None:
        cfg = make_cfg()
        cfg.driver.mode = "real"
        cfg.driver.plugin = ""
        client = FakePlatformClient()
        client.devices["dev_1"] = {"id": "dev_1", "serial": "LA4-A-001", "name": "Test Arm", "model": "LiteArm V4"}
        driver = FakeArmDriver(max_joint_speed=0.5)

        def fail_policy():
            raise RunnerError("no VLA model configured")

        svc = StationService(
            cfg,
            self.creds,
            cfg_path=self.tmp / "station.yaml",
            creds_path=self.tmp / "credentials",
            client=client,
            driver=driver,
            policy_factory=fail_policy,
        )
        svc.start()
        try:
            self.assertFalse(driver._opened)
            home = svc.command("home")
            self.assertTrue(home["ok"], home)
            self.assertTrue(driver._opened)
            self.assertEqual(svc.snapshot()["station"]["state"], "idle")
            # start still requires the VLA policy, but the arm stays connected after it fails
            started = svc.command("start")
            self.assertFalse(started["ok"])
            self.assertIn("policy open failed", started["message"])
            self.assertTrue(driver._opened)
            self.assertTrue(svc.command("estop")["ok"])
        finally:
            svc.shutdown()

    def test_real_driver_opens_lazily_while_station_stays_online(self) -> None:
        cfg = make_cfg()
        cfg.driver.mode = "real"
        cfg.driver.plugin = ""
        cfg.cameras["top"] = CameraConfig(device="/dev/video0", role="top", type="fake")
        client = FakePlatformClient()
        client.devices["dev_1"] = {"id": "dev_1", "serial": "LA4-A-001", "name": "Test Arm", "model": "LiteArm V4"}

        class CountingDriver(FakeArmDriver):
            def __init__(self) -> None:
                super().__init__(max_joint_speed=0.5)
                self.opens = 0
                self.closes = 0

            def open(self) -> None:
                self.opens += 1
                super().open()

            def close(self) -> None:
                self.closes += 1
                super().close()

        driver = CountingDriver()
        svc = StationService(
            cfg,
            self.creds,
            cfg_path=self.tmp / "station.yaml",
            creds_path=self.tmp / "credentials",
            client=client,
            driver=driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
        )
        svc.start()
        try:
            # Arm is not opened/enabled at station start, but platform link and cameras are up.
            self.assertEqual(driver.opens, 0)
            self.assertFalse(driver._opened)
            snap = svc.snapshot()
            self.assertTrue(snap["platform"]["online"])
            self.assertEqual(snap["station"]["state"], "idle")
            self.assertFalse(snap["station"]["arm"]["connected"])
            self.assertEqual(snap["station"]["arm"]["state"], "offline")
            self.assertFalse(snap["station"]["driver"]["connected"])
            caps = svc._runtime_capabilities()
            self.assertFalse(caps["arm_connected"])
            self.assertEqual(caps["arm_state"], "offline")
            self.assertIn("top", caps["camera_status"])
            # stop/home/reset do not touch the arm and are refused cleanly.
            refused = svc.command("stop")
            self.assertFalse(refused["ok"])
            self.assertIn("arm", refused["message"].lower())
            self.assertEqual(driver.opens, 0)
            # Only an explicit start opens the arm driver.
            res = svc.command("start")
            self.assertTrue(res["ok"], res)
            self.assertEqual(driver.opens, 1)
            self.assertTrue(driver._opened)
            time.sleep(0.1)
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "running")
            self.assertTrue(snap["station"]["arm"]["connected"])
            self.assertTrue(svc._runtime_capabilities()["arm_connected"])
            self.assertTrue(svc.snapshot()["platform"]["online"])
        finally:
            svc.shutdown()
        self.assertEqual(driver.closes, 1)

    def test_arm_open_failure_keeps_heartbeat_and_reports_arm_offline(self) -> None:
        cfg = make_cfg()
        cfg.driver.mode = "real"
        cfg.driver.plugin = ""
        client = FakePlatformClient()
        client.devices["dev_1"] = {"id": "dev_1", "serial": "LA4-A-001", "name": "Test Arm", "model": "LiteArm V4"}

        class BrokenDriver(FakeArmDriver):
            def open(self) -> None:
                raise RuntimeError("No LiteGrip hold feedback")

            def close(self) -> None:
                return None

        driver = BrokenDriver()
        svc = StationService(
            cfg,
            self.creds,
            cfg_path=self.tmp / "station.yaml",
            creds_path=self.tmp / "credentials",
            client=client,
            driver=driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
        )
        svc.start()
        try:
            self.assertTrue(svc.snapshot()["platform"]["online"])
            res = svc.command("start")
            self.assertFalse(res["ok"])
            self.assertIn("No LiteGrip hold feedback", res["message"])
            self.assertIn("机械臂", res["message"])
            # Failed start does not kill the station or platform heartbeat.
            self.assertTrue(client.heartbeats)
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "idle")
            self.assertFalse(snap["station"]["arm"]["connected"])
            self.assertIn("No LiteGrip hold feedback", snap["station"]["reason"])
            self.assertTrue(snap["platform"]["online"])
            time.sleep(0.1)
            self.assertEqual(svc.snapshot()["platform"]["online"], True)
        finally:
            svc.shutdown()

    def test_start_does_not_register_device(self) -> None:
        client = FakePlatformClient()
        client.devices["dev_1"] = {"id": "dev_1", "serial": "LA4-A-001", "name": "Test Arm", "model": "LiteArm V4"}
        svc = self._service(client=client)
        svc.start()
        try:
            self.assertEqual(client.register_calls, 0)
            self.assertTrue(client.heartbeats)
        finally:
            svc.shutdown()


if __name__ == "__main__":
    unittest.main()
