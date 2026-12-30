from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from litearm_station.config import (
    ArmConfig,
    Credentials,
    StationConfig,
    load_credentials,
    load_station_config,
    save_credentials,
)
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.platform_client import PlatformApiError
from litearm_station.setup import run_setup
from litearm_station.station.runner import (
    LocalLock,
    RunnerError,
    read_lock_info,
    run_dry_run,
    run_robot_down,
    run_robot_run,
    run_robot_up,
)


class FakePlatformClient:
    def __init__(self) -> None:
        self.devices: dict[str, dict] = {}
        self.heartbeats: list[str | None] = []
        self.lease_session: str | None = None
        self.released: list[str] = []
        self.fail_heartbeat: Exception | None = None
        self.register_keys: list[str | None] = []

    def register_device(self, serial, *, name=None, model=None, firmware_version=None,
                        sdk_version=None, capabilities=None, idempotency_key=None):
        self.register_keys.append(idempotency_key)
        existing = self.devices.get(serial)
        device = existing or {"id": f"dev_{len(self.devices) + 1}", "serial": serial, "status": "OFFLINE"}
        device.update({"name": name or serial, "capabilities": capabilities})
        self.devices[serial] = device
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


def make_cfg(tmp: str, driver_mode: str = "fake") -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.name = "Test Arm"
    cfg.robot.embodiment = "litearm"
    cfg.arms["follower_l"] = ArmConfig(
        port="/dev/ttyACM0", home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0]
    )
    cfg.driver.mode = driver_mode
    cfg.station.control_hz = 50.0
    cfg.station.max_speed = 0.5
    cfg.station.heartbeat_interval_s = 0.05
    cfg.station.lease_ttl_s = 0.2
    cfg.station.heartbeat_timeout_s = 0.3
    cfg.station.safe_stop = "home"
    return cfg


class SetupTest(unittest.TestCase):
    def test_setup_saves_and_registers_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            old_home = os.environ.get("LITEARM_HOME")
            os.environ["LITEARM_HOME"] = str(tmp)
            try:
                station_path = tmp / "station.yaml"
                creds_path = tmp / "credentials"
                creds = Credentials(api_key="lta_key", api_url="https://platform.test")
                save_credentials(creds, creds_path)
                client = FakePlatformClient()
                out: list[str] = []
                first = run_setup(
                    existing=StationConfig(),
                    creds=creds,
                    creds_path=creds_path,
                    station_path=station_path,
                    client=client,
                    serial="LA4-A-001",
                    name="LiteArm A",
                    discovered_ports=["/dev/ttyACM0"],
                    discovered_cameras=["/dev/video0"],
                    stdout=out.append,
                )
                self.assertEqual(first["device"]["id"], "dev_1")
                saved = load_station_config(station_path)
                self.assertEqual(saved.robot.id, "dev_1")
                self.assertEqual(saved.arms["follower_l"].port, "/dev/ttyACM0")
                self.assertEqual(saved.cameras, {})

                second = run_setup(
                    existing=saved,
                    creds=creds,
                    creds_path=creds_path,
                    station_path=station_path,
                    client=client,
                    serial="LA4-A-001",
                    name="LiteArm A",
                    discovered_ports=["/dev/ttyACM0"],
                    discovered_cameras=["/dev/video0"],
                    stdout=out.append,
                )
                self.assertEqual(second["device"]["id"], "dev_1")
                self.assertEqual(len(client.devices), 1)
                self.assertEqual(client.register_keys, [None, None])
                self.assertTrue(any("registered_at=" in line for line in out))
                self.assertTrue(any("updated existing binding" in line for line in out))
            finally:
                if old_home is None:
                    os.environ.pop("LITEARM_HOME", None)
                else:
                    os.environ["LITEARM_HOME"] = old_home


class RunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.cfg = make_cfg(self._tmp.name)
        self.creds = Credentials(api_key="lta_key", api_url="https://platform.test")

    def tearDown(self) -> None:
        if self._old_home is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old_home
        self._tmp.cleanup()

    def test_dry_run_reads_joints_without_commands(self) -> None:
        driver = FakeArmDriver(read_only=True, q0=np.array(self.cfg.arms["follower_l"].home))
        out: list[str] = []
        result = run_dry_run(self.cfg, duration_s=0.05, driver=driver, stdout=out.append)
        self.assertGreater(result["samples"], 0)
        self.assertEqual(driver.commands, [])
        self.assertTrue(any("read-only" in line for line in out))

    def test_robot_up_heartbeat_autostart_and_clean_shutdown(self) -> None:
        client = FakePlatformClient()
        driver = FakeArmDriver(max_joint_speed=0.5)
        out: list[str] = []
        result = run_robot_up(
            self.cfg,
            self.creds,
            client=client,
            driver=driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
            duration_s=0.3,
            autostart=True,
            stdin_commands=False,
            log_interval_s=0.1,
            stdout=out.append,
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("BUSY", client.heartbeats)
        self.assertEqual(client.heartbeats[-1], "OFFLINE")
        self.assertIsNone(client.lease_session)
        self.assertEqual(len(client.released), 1)
        self.assertGreater(result["controller"]["ticks"], 0)
        self.assertIsNone(read_lock_info("dev_1"))
        self.assertTrue(any("summary" in line for line in out))

    def test_robot_up_rejects_second_controller(self) -> None:
        client = FakePlatformClient()
        client.lease_session = "other-session"
        driver = FakeArmDriver()
        with self.assertRaises(RunnerError):
            run_robot_up(
                self.cfg,
                self.creds,
                client=client,
                driver=driver,
                duration_s=0.1,
                stdin_commands=False,
                stdout=lambda _: None,
            )
        self.assertIsNone(read_lock_info("dev_1"))

    def test_local_lock_blocks_second_process(self) -> None:
        lock = LocalLock("dev_1")
        lock.acquire("session-1", "dev_1")
        try:
            other = LocalLock("dev_1")
            with self.assertRaises(RunnerError):
                other.acquire("session-2", "dev_1")
        finally:
            lock.release()

    def test_robot_run_closed_loop(self) -> None:
        client = FakePlatformClient()
        ready = np.array(self.cfg.arms["follower_l"].home)
        driver = FakeArmDriver(max_joint_speed=0.5, q0=ready)
        calls = {"n": 0}

        def policy(obs):
            calls["n"] += 1
            return np.zeros(7)

        out: list[str] = []
        result = run_robot_run(
            self.cfg,
            self.creds,
            "demo",
            max_s=0.3,
            client=client,
            driver=driver,
            policy=policy,
            log_interval_s=0.1,
            stdout=out.append,
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertGreater(calls["n"], 0)
        self.assertGreater(len(driver.commands), 0)
        self.assertEqual(client.heartbeats[-1], "OFFLINE")
        self.assertIsNone(client.lease_session)
        self.assertIsNone(read_lock_info("dev_1"))

    def test_disconnect_triggers_safe_stop(self) -> None:
        client = FakePlatformClient()
        driver = FakeArmDriver(max_joint_speed=0.5)
        out: list[str] = []
        # Heartbeat fails immediately after acquire; after timeout the controller safe-stops.
        original_heartbeat = client.heartbeat
        hb_calls = {"n": 0}

        def heartbeat(device_id, **kwargs):
            hb_calls["n"] += 1
            if hb_calls["n"] > 1:
                raise PlatformApiError(500, "server_error", "boom")
            return original_heartbeat(device_id, **kwargs)

        client.heartbeat = heartbeat  # type: ignore[method-assign]
        result = run_robot_up(
            self.cfg,
            self.creds,
            client=client,
            driver=driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
            duration_s=0.5,
            autostart=True,
            stdin_commands=False,
            log_interval_s=0.2,
            stdout=out.append,
        )
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("safe_stop", result["controller"]["state"])
        self.assertTrue(any("disconnect" in line for line in out))

    def test_robot_down_cleans_stale_lock(self) -> None:
        lock = LocalLock("dev_1")
        lock.acquire("stale-session", "dev_1")
        # Simulate a dead process holding a stale lock file.
        path = lock.path
        info = json.loads(path.read_text())
        info["pid"] = 99999999
        path.write_text(json.dumps(info))
        # Release the flock handle without unlinking so the stale file remains.
        if lock._handle is not None:
            lock._handle.close()
            lock._handle = None
        client = FakePlatformClient()
        result = run_robot_down(self.cfg, self.creds, client=client, stdout=lambda _: None)
        self.assertTrue(result["cleaned"])
        self.assertEqual(client.heartbeats[-1], "OFFLINE")
        self.assertIn("stale-session", client.released)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
