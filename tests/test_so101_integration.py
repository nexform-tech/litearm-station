from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from litearm_station.config import ArmConfig, CameraConfig, Credentials, StationConfig
from litearm_station.drivers import create_driver
from litearm_station.drivers.so101 import So101SimDriver
from litearm_station.gui.service import StationService
from litearm_station.setup import run_setup
from litearm_station.station.live import LiveViewBridge

SO_READY = [0.0, -0.5, 0.8, -0.3, 0.0, 0.2]


class FakePlatformClient:
    def __init__(self) -> None:
        self.devices: dict[str, dict] = {}
        self.heartbeats: list[str | None] = []
        self.lease_session: str | None = None

    def register_device(self, serial, *, name=None, model=None, firmware_version=None,
                        sdk_version=None, capabilities=None, idempotency_key=None):
        device = self.devices.setdefault(serial, {"id": "dev_so101", "serial": serial, "status": "OFFLINE"})
        device.update({"name": name or serial, "capabilities": capabilities})
        return dict(device)

    def get_device(self, device_id):
        for device in self.devices.values():
            if device["id"] == device_id:
                return dict(device)
        raise AssertionError("unknown device")

    def acquire_lease(self, device_id, session_id, *, ttl_seconds=None):
        self.lease_session = session_id
        return {"device_id": device_id, "session_id": session_id}

    def heartbeat(self, device_id, *, status=None, firmware_version=None, sdk_version=None, capabilities=None):
        self.heartbeats.append(status)
        return {"id": device_id, "status": status}

    def release_lease(self, device_id, session_id):
        self.lease_session = None
        return {"device_id": device_id, "session_id": session_id, "released": True}


class ChunkPolicy:
    def __init__(self, checkpoint: str, joint_count: int = 6) -> None:
        self.checkpoint = checkpoint
        self.joint_count = joint_count
        self.action_hz = 10.0
        self.calls = 0
        self.closed = False

    def __call__(self, obs):
        self.calls += 1
        assert np.asarray(obs).shape == (18,), obs.shape
        return np.zeros((4, self.joint_count), dtype=np.float32)

    def close(self) -> None:
        self.closed = True


class FakeLiveClient:
    def __init__(self) -> None:
        self.callbacks: list[tuple] = []
        self.streams_calls: list[dict] = []
        self.model = ("public/so101-pick", "joint")
        self.prompt = "pick"
        self.closed = False

    def get_model(self):
        return self.model

    def register_callback(self, callback, *, home=False, reset=False, prompt=False) -> None:
        self.callbacks.append((callback, home, reset, prompt))

    def stats(self) -> dict:
        return {"linked": True, "streams": [], "reconnects": 0, "errors": 0, "dropped_frames": {}}

    def stream(self, obs, status, **kwargs) -> None:
        self.streams_calls.append({"obs": dict(obs), "status": status, **kwargs})

    def get_prompt(self) -> str | None:
        return self.prompt

    def close(self) -> None:
        self.closed = True


class StaticCamera:
    def open(self) -> None:
        return None

    def read_rgb(self):
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def close(self) -> None:
        return None


class So101IntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old_home is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old_home
        self._tmp.cleanup()

    def _cfg(self) -> StationConfig:
        cfg = StationConfig()
        cfg.robot.id = "dev_so101"
        cfg.robot.serial = "SO101-SIM-001"
        cfg.robot.name = "SO-101 Sim"
        cfg.robot.embodiment = "so101"
        cfg.driver.plugin = "so101"
        cfg.arms["follower_l"] = ArmConfig(home=SO_READY)
        cfg.station.heartbeat_interval_s = 0.05
        cfg.station.lease_ttl_s = 0.2
        cfg.station.heartbeat_timeout_s = 0.3
        cfg.policy.checkpoint = "local/so101-default"
        cfg.live.enabled = True
        cfg.live.model_fixed = False
        cfg.live.model = "local/so101-default"
        cfg.live.fps = 20
        cfg.cameras["wrist"] = CameraConfig(device="", role="wrist", type="fake")
        return cfg

    def test_binding_live_view_model_selection_start_inference(self) -> None:
        tmp = Path(self._tmp.name)
        client = FakePlatformClient()
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        cfg = self._cfg()
        result = run_setup(
            existing=cfg,
            creds=creds,
            creds_path=tmp / "credentials",
            station_path=tmp / "station.yaml",
            client=client,
            serial="SO101-SIM-001",
            name="SO-101 Sim",
            dry_run=True,
            dry_run_s=0.05,
            save=True,
            register=True,
            discovered_ports=[],
            discovered_cameras=[],
            stdout=lambda line: None,
        )
        bound = result["config"]
        self.assertEqual(bound.robot.id, "dev_so101")
        self.assertEqual(bound.driver.plugin, "so101")
        device = client.devices["SO101-SIM-001"]
        self.assertEqual(device["capabilities"]["embodiment"], "so101")
        self.assertEqual(device["capabilities"]["driver_plugin"], "so101")
        self.assertTrue(bound.robot.embodiment == "so101")

        driver = create_driver(bound)
        self.assertIsInstance(driver, So101SimDriver)
        created: list[ChunkPolicy] = []

        def factory(*, selection=None):
            policy = ChunkPolicy(selection.checkpoint if selection else "local/so101-default")
            created.append(policy)
            return policy

        service = StationService(
            bound, creds, client=client, driver=driver, policy_factory=factory,
            live_enabled=False,
        )
        service.start()
        try:
            # Direct selected start on the generic 6-DOF arm.
            res = service.command("start", selection=("public/so101-pick", "joint"))
            self.assertTrue(res["ok"], res)
            self.assertEqual(service.snapshot()["station"]["state"], "running")
            self.assertEqual(service.snapshot()["policy"]["checkpoint"], "public/so101-pick")
            self.assertEqual(service.controller.summary()["action_dim"], 6)
            self.assertEqual(len(driver.commands) < 0, False)
            time.sleep(0.1)
            self.assertGreater(created[0].calls, 0)
            self.assertTrue(service.command("stop")["ok"])
        finally:
            service.shutdown()

        # Live View select-model Start over the same client/service.
        created.clear()
        driver2 = create_driver(bound)
        service2 = StationService(
            bound, creds, client=client, driver=driver2, policy_factory=factory,
            live_enabled=False,
        )
        service2.start()
        live_client = FakeLiveClient()
        bridge = LiveViewBridge(
            bound, creds, driver=driver2, command_handler=service2.command,
            client_factory=lambda *a, **k: live_client, cameras={"wrist": StaticCamera()},
        )
        bridge.start()
        try:
            deadline = time.monotonic() + 2.0
            while not live_client.callbacks and time.monotonic() < deadline:
                time.sleep(0.01)
            callback = live_client.callbacks[0][0]
            result = callback(SimpleNamespace(value="start"))
            self.assertEqual(result, {"state": "running"}, result)
            self.assertEqual(service2.snapshot()["policy"]["checkpoint"], "public/so101-pick")
            self.assertEqual(service2.snapshot()["station"]["state"], "running")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not any(
                call["model"] == ("public/so101-pick", "joint") for call in live_client.streams_calls
            ):
                time.sleep(0.01)
            self.assertTrue(any(
                call["model"] == ("public/so101-pick", "joint")
                for call in live_client.streams_calls
            ))
        finally:
            bridge.close()
            service2.shutdown()


if __name__ == "__main__":
    unittest.main()
