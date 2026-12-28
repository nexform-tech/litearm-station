from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from litearm_station.cameras.base import FakeCamera
from litearm_station.config import (
    ArmConfig,
    CameraConfig,
    ConfigError,
    Credentials,
    StationConfig,
    config_from_dict,
    config_to_dict,
)
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.station.live import LiveBridgeError, LiveViewBridge, map_station_state


class FakePlatformClient:
    def __init__(self) -> None:
        self.statuses: list[str | None] = []
        self.session: str | None = None

    def acquire_lease(self, device_id, session_id, *, ttl_seconds=None):
        self.session = session_id
        return {"device_id": device_id, "session_id": session_id, "ttl_seconds": ttl_seconds}

    def heartbeat(self, device_id, *, status=None, firmware_version=None, sdk_version=None, capabilities=None):
        self.statuses.append(status)
        return {"id": device_id, "status": status}

    def release_lease(self, device_id, session_id):
        self.session = None
        return {"device_id": device_id, "session_id": session_id, "released": True}


class FakeLiveClient:
    def __init__(self, *, streams: list[str] | None = None) -> None:
        self.streams = list(streams or [])
        self.callbacks: list[tuple] = []
        self.streams_calls: list[dict] = []
        self.prompt: str | None = None
        self.closed = False
        self.linked = True

    def register_callback(self, callback, *, home=False, reset=False, prompt=False) -> None:
        self.callbacks.append((callback, home, reset, prompt))

    def stats(self) -> dict:
        return {"linked": self.linked, "streams": list(self.streams), "reconnects": 0, "errors": 0,
                "dropped_frames": {}}

    def stream(self, obs, status, **kwargs) -> None:
        self.streams_calls.append({"obs": dict(obs), "status": status, **kwargs})

    def get_prompt(self) -> str | None:
        return self.prompt

    def close(self) -> None:
        self.closed = True


class StaticCamera:
    def __init__(self) -> None:
        self.opened = False
        self.closed = False
        self.frame = np.full((4, 4, 3), 7, dtype=np.uint8)

    def open(self) -> None:
        self.opened = True

    def read_rgb(self):
        return self.frame

    def close(self) -> None:
        self.closed = True


class BridgeTest(unittest.TestCase):
    def _cfg(self) -> StationConfig:
        cfg = StationConfig()
        cfg.robot.id = "dev_1"
        cfg.cameras["top"] = CameraConfig(device="", role="top", type="fake")
        cfg.live.enabled = True
        cfg.live.fps = 50
        cfg.live.prompt = "bounce"
        return cfg

    def _wait(self, predicate, timeout=2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def test_events_map_to_command_handler(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000",
                            gateway_url="http://127.0.0.1:8080")
        commands: list[str] = []
        results: list[dict] = []

        def handler(command: str) -> dict:
            commands.append(command)
            if command == "start":
                return {"ok": True, "state": "running"}
            if command == "home":
                return {"ok": False, "state": "idle", "message": "blocked"}
            return {"ok": True, "state": "idle"}

        client = FakeLiveClient(streams=["top"])
        cameras = {"top": StaticCamera()}
        bridge = LiveViewBridge(
            cfg,
            creds,
            command_handler=handler,
            client_factory=lambda *a, **k: client,
            cameras=cameras,
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
            callback, home, reset, prompt = client.callbacks[0]
            self.assertTrue(home and reset and prompt)
            self.assertEqual(callback(SimpleNamespace(value="start")), {"state": "running"})
            self.assertEqual(bridge._on_event(SimpleNamespace(value="end")), {"state": "idle"})
            self.assertEqual(bridge._on_event(SimpleNamespace(value="home")),
                             {"state": "idle", "error": "blocked"})
            self.assertEqual(bridge._on_event(SimpleNamespace(value="reset")), {"state": "idle"})
            # A task while running ends the current run; task text is kept for the status.
            client.prompt = "bounce-v2"
            bridge.update_robot(status="running", joints=[0.0] * 7)
            self.assertEqual(bridge._on_event(SimpleNamespace(value="prompt")), {"state": "idle"})
            self.assertEqual(commands, ["start", "stop", "home", "reset", "stop"])
            self.assertEqual(bridge.stats()["task"], "bounce-v2")
            # A prompt while idle does not issue a command.
            bridge.update_robot(status="idle")
            self.assertEqual(bridge._on_event(SimpleNamespace(value="prompt")), {"state": "idle"})
            self.assertEqual(commands[-1], "stop")
        finally:
            bridge.close()
        self.assertTrue(client.closed)
        self.assertTrue(cameras["top"].closed)

    def test_publishes_only_watched_cameras_and_keeps_last_frame(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        client = FakeLiveClient(streams=[])
        camera = StaticCamera()
        bridge = LiveViewBridge(
            cfg, creds, client_factory=lambda *a, **k: client, cameras={"top": camera}
        )
        bridge.update_robot(status="running", joints=list(range(7)))
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.streams_calls) >= 2))
            self.assertEqual(client.streams_calls[-1]["obs"], {})
            client.streams.append("top")
            self.assertTrue(self._wait(lambda: any("video.top" in c["obs"] for c in client.streams_calls)))
            call = next(c for c in client.streams_calls if "video.top" in c["obs"])
            self.assertIs(call["obs"]["video.top"], camera.frame)
            self.assertEqual(call["status"], "running")
            self.assertEqual(call["prompt"], "bounce")
            self.assertEqual(call["model"], (cfg.policy.checkpoint, None))
            self.assertEqual(call["arms"], {"follower_l": ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.0)})
            stats = bridge.stats()
            self.assertTrue(stats["connected"])
            self.assertEqual(stats["streams"], ["top"])
            self.assertGreater(stats["frames_captured"], 0)
        finally:
            bridge.close()

    def test_client_factory_failure_does_not_raise(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")

        def boom(*args, **kwargs):
            raise RuntimeError("no relay")

        logs: list[tuple[str, str]] = []
        bridge = LiveViewBridge(
            cfg, creds, client_factory=boom, cameras={"top": StaticCamera()},
            log=lambda level, message: logs.append((level, message)),
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: "no relay" in bridge.stats()["last_error"]))
            self.assertFalse(bridge.stats()["connected"])
            self.assertTrue(any("no relay" in message for _, message in logs))
        finally:
            bridge.close()

    def test_missing_robot_id_raises(self) -> None:
        cfg = self._cfg()
        cfg.robot.id = ""
        bridge = LiveViewBridge(cfg, Credentials(api_key="k", gateway_url="http://127.0.0.1:8080"),
                                cameras={"top": StaticCamera()})
        with self.assertRaises(LiveBridgeError):
            bridge.start()

    def test_state_mapping(self) -> None:
        self.assertEqual(map_station_state("running"), "running")
        self.assertEqual(map_station_state("error"), "error")
        for value in ("idle", "safe_stop", "stopping", ""):
            self.assertEqual(map_station_state(value), "idle")


class LiveConfigTest(unittest.TestCase):
    def test_live_and_camera_fields_round_trip(self) -> None:
        cfg = StationConfig()
        cfg.cameras["top"] = CameraConfig(
            type="mujoco", role="top", width=640, height=360,
            lookat=[0.44, 0.0, 0.36], distance=1.0, azimuth=180.0, elevation=-30.0,
        )
        cfg.live.enabled = True
        cfg.live.cameras = ["top"]
        cfg.live.fps = 15
        cfg.live.relay_url = "http://127.0.0.1:8080"
        cfg.live.prompt = "bounce"
        cfg.driver.realtime = True
        cfg.station.ball_drop_height_m = 0.3
        cfg.station.ball_drop_velocity = [0.0, 0.0, -0.5]
        data = config_to_dict(cfg)
        loaded = config_from_dict(data)
        self.assertEqual(loaded.live.cameras, ["top"])
        self.assertEqual(loaded.live.fps, 15)
        self.assertEqual(loaded.cameras["top"].azimuth, 180.0)
        self.assertTrue(loaded.driver.realtime)
        self.assertEqual(loaded.station.ball_drop_velocity, [0.0, 0.0, -0.5])

    def test_validation_rejects_bad_live_and_camera_config(self) -> None:
        cfg = StationConfig()
        cfg.cameras["top"] = CameraConfig(type="mujoco")
        with self.assertRaises(ConfigError):
            config_from_dict(config_to_dict(cfg))

        cfg = StationConfig()
        cfg.live.fps = 0
        with self.assertRaises(ConfigError):
            config_from_dict(config_to_dict(cfg))

        cfg = StationConfig()
        cfg.live.cameras = ["missing"]
        with self.assertRaises(ConfigError):
            config_from_dict(config_to_dict(cfg))

        cfg = StationConfig()
        cfg.cameras["top"] = CameraConfig(type="bogus")
        with self.assertRaises(ConfigError):
            config_from_dict(config_to_dict(cfg))


class FakeBridge:
    def __init__(self, service) -> None:
        self.service = service
        self.updates: list[dict] = []
        self.closed = False
        self.robot_id = "dev_1"

    def start(self) -> "FakeBridge":
        return self

    def update_robot(self, **kwargs) -> None:
        self.updates.append(kwargs)

    def stats(self) -> dict:
        return {"enabled": True, "connected": True, "updates": len(self.updates)}

    def close(self) -> None:
        self.closed = True


class ServiceLiveAndBallTest(unittest.TestCase):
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
        cfg.robot.id = "dev_1"
        cfg.robot.serial = "LA4-A-001"
        cfg.driver.mode = "fake"
        cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.0] * 7)
        cfg.station.heartbeat_interval_s = 0.05
        cfg.station.lease_ttl_s = 0.2
        cfg.station.heartbeat_timeout_s = 0.3
        cfg.station.bounce_span = [0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16]
        cfg.station.ready_center = [0.44, 0.0, 0.36]
        cfg.cameras["top"] = CameraConfig(device="", role="top", type="fake")
        return cfg

    def test_start_and_reset_toss_ball_and_live_updates(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        driver = FakeArmDriver(max_joint_speed=0.5)
        tossed: list[tuple] = []
        original_reset = driver.reset_ball

        def reset_ball(pos, vel=None):
            tossed.append((np.asarray(pos, dtype=float).copy(), vel))
            return original_reset(pos, vel)

        driver.reset_ball = reset_ball  # type: ignore[method-assign]
        created: list[FakeBridge] = []

        def factory(service):
            bridge = FakeBridge(service)
            created.append(bridge)
            return bridge

        service = StationService(
            cfg, creds, client=FakePlatformClient(), driver=driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
            live_enabled=True, live_bridge_factory=factory,
        )
        service.start()
        try:
            self.assertEqual(len(created), 1)
            self.assertIs(service.live, created[0])
            self.assertTrue(service.command("start")["ok"])
            time.sleep(0.15)
            ball = driver.ball_state()
            self.assertIsNotNone(ball)
            self.assertEqual(len(tossed), 1)
            np.testing.assert_allclose(tossed[0][0], [0.44, 0.0, 0.36 + cfg.station.ball_drop_height_m])
            self.assertTrue(created[0].updates)
            self.assertEqual(created[0].updates[-1]["status"], "running")
            self.assertTrue(service.snapshot()["live"]["enabled"])
            self.assertTrue(service.command("reset")["ok"])
            self.assertEqual(len(tossed), 2)
            np.testing.assert_allclose(tossed[1][0], [0.44, 0.0, 0.36 + cfg.station.ball_drop_height_m])
        finally:
            service.shutdown()
        self.assertTrue(created[0].closed)

    def test_live_bridge_failure_does_not_block_start(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")

        def broken_factory(service):
            raise RuntimeError("live unavailable")

        service = StationService(
            cfg, creds, client=FakePlatformClient(), driver=FakeArmDriver(max_joint_speed=0.5),
            policy_factory=lambda: (lambda obs: np.zeros(7)),
            live_enabled=True, live_bridge_factory=broken_factory,
        )
        service.start()
        try:
            self.assertIsNone(service.live)
            self.assertIn("live unavailable", service.snapshot()["live"]["error"])
            self.assertTrue(service.command("start")["ok"])
        finally:
            service.shutdown()


class FakeCameraTest(unittest.TestCase):
    def test_read_rgb_is_animated_and_none_when_closed(self) -> None:
        cam = FakeCamera(name="top")
        self.assertIsNone(cam.read_rgb())
        cam.open()
        first = cam.read_rgb()
        self.assertEqual(first.shape, (240, 320, 3))
        self.assertEqual(first.dtype, np.uint8)
        time.sleep(0.05)
        second = cam.read_rgb()
        self.assertFalse(np.array_equal(first, second))
        cam.close()
        self.assertIsNone(cam.read_rgb())


if __name__ == "__main__":
    unittest.main()
