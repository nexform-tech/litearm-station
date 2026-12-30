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
    capabilities,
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
        self.model: tuple | None = (None, None)
        self.model_error: Exception | None = None
        self.get_model_calls = 0
        self.closed = False
        self.linked = True

    def get_model(self):
        self.get_model_calls += 1
        if self.model_error is not None:
            raise self.model_error
        return self.model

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
            self.assertEqual(call["model"], (cfg.policy.checkpoint or None, None))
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

    def test_model_fixed_false_start_reads_selection_and_reports_it(self) -> None:
        cfg = self._cfg()
        cfg.live.model_fixed = False
        cfg.live.model = "local/default-model"
        cfg.policy.checkpoint = "local/policy-default"
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        calls: list[tuple] = []

        def handler(command: str, *, selection=None) -> dict:
            calls.append((command, selection))
            return {"ok": True, "state": "running" if command == "start" else "idle"}

        client = FakeLiveClient(streams=[])
        client.model = ("public/other-model", "eef")
        factory_kwargs: list[dict] = []

        def factory(*args, **kwargs):
            factory_kwargs.append(kwargs)
            return client

        bridge = LiveViewBridge(
            cfg, creds, command_handler=handler, client_factory=factory,
            cameras={"top": StaticCamera()},
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
            self.assertEqual(factory_kwargs[0]["model_fixed"], False)
            self.assertIsNone(factory_kwargs[0]["dream_client"])
            callback = client.callbacks[0][0]
            self.assertEqual(callback(SimpleNamespace(value="start")), {"state": "running"})
            self.assertEqual(client.get_model_calls, 1)
            self.assertEqual(len(calls), 1)
            command, selection = calls[0]
            self.assertEqual(command, "start")
            self.assertEqual(selection.checkpoint, "public/other-model")
            self.assertEqual(selection.action_space, "eef")
            self.assertEqual(selection.as_tuple(), ("public/other-model", "eef"))
            self.assertTrue(
                self._wait(lambda: any(
                    call["model"] == ("public/other-model", "eef")
                    for call in client.streams_calls
                ))
            )
            stats = bridge.stats()
            self.assertEqual(stats["model"], "public/other-model")
            self.assertEqual(stats["action_space"], "eef")
            self.assertFalse(stats["model_fixed"])
            self.assertTrue(stats["supports_model_selection"])
        finally:
            bridge.close()

    def test_model_fixed_false_empty_selection_keeps_current_model(self) -> None:
        cfg = self._cfg()
        cfg.live.model_fixed = False
        cfg.live.model = "local/default-model"
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        commands: list[str] = []

        def handler(command: str, *, selection=None) -> dict:
            commands.append(command)
            self.assertIsNone(selection)
            return {"ok": True, "state": "running"}

        client = FakeLiveClient(streams=[])
        client.model = (None, None)
        bridge = LiveViewBridge(
            cfg, creds, command_handler=handler,
            client_factory=lambda *a, **k: client, cameras={"top": StaticCamera()},
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
            self.assertEqual(bridge._on_event(SimpleNamespace(value="start")), {"state": "running"})
            self.assertEqual(commands, ["start"])
            self.assertEqual(client.get_model_calls, 1)
            self.assertTrue(self._wait(lambda: bool(client.streams_calls)))
            self.assertEqual(client.streams_calls[-1]["model"], ("local/default-model", None))
        finally:
            bridge.close()

    def test_model_fixed_false_invalid_selection_is_rejected_safely(self) -> None:
        cfg = self._cfg()
        cfg.live.model_fixed = False
        cfg.live.model = "local/default-model"
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        invalid_selections = [
            ("", None),
            ("   ", None),
            (None, "joint"),
            ("model", "cartesian"),
            ("model", 7),
            (123, "joint"),
            ("x" * 129, None),
            "bad-shape",
        ]
        for selection in invalid_selections:
            commands: list[tuple] = []

            def handler(command: str, *, selection=None) -> dict:
                commands.append((command, selection))
                return {"ok": True, "state": "running"}

            client = FakeLiveClient(streams=[])
            client.model = selection
            bridge = LiveViewBridge(
                cfg, creds, command_handler=handler,
                client_factory=lambda *a, **k: client, cameras={"top": StaticCamera()},
            )
            bridge.update_robot(status="idle")
            bridge.start()
            try:
                self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
                result = bridge._on_event(SimpleNamespace(value="start"))
                self.assertIn("error", result, msg=f"selection={selection!r}")
                self.assertEqual(commands, [], msg=f"selection={selection!r}")
                self.assertEqual(bridge.model_state(), ("local/default-model", None))
            finally:
                bridge.close()

        # get_model() failing must also refuse Start instead of raising.
        commands = []

        def handler(command: str, *, selection=None) -> dict:
            commands.append(command)
            return {"ok": True, "state": "running"}

        client = FakeLiveClient(streams=[])
        client.model_error = RuntimeError("bad link")
        bridge = LiveViewBridge(
            cfg, creds, command_handler=handler,
            client_factory=lambda *a, **k: client, cameras={"top": StaticCamera()},
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
            result = bridge._on_event(SimpleNamespace(value="start"))
            self.assertIn("get_model failed", result["error"])
            self.assertEqual(commands, [])
        finally:
            bridge.close()

    def test_model_fixed_false_none_from_get_model_is_empty_selection(self) -> None:
        cfg = self._cfg()
        cfg.live.model_fixed = False
        cfg.live.model = "local/default-model"
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        commands: list[tuple] = []

        def handler(command: str, *, selection=None) -> dict:
            commands.append((command, selection))
            return {"ok": True, "state": "running"}

        client = FakeLiveClient(streams=[])
        client.model = None
        bridge = LiveViewBridge(
            cfg, creds, command_handler=handler,
            client_factory=lambda *a, **k: client, cameras={"top": StaticCamera()},
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
            self.assertEqual(bridge._on_event(SimpleNamespace(value="start")), {"state": "running"})
            self.assertEqual(commands, [("start", None)])
        finally:
            bridge.close()

    def test_legacy_handler_rejects_non_matching_selection_but_allows_same_model(self) -> None:
        cfg = self._cfg()
        cfg.live.model_fixed = False
        cfg.live.model = "local/default-model"
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        commands: list[str] = []

        def legacy_handler(command: str) -> dict:  # no selection keyword
            commands.append(command)
            return {"ok": True, "state": "running"}

        client = FakeLiveClient(streams=[])
        bridge = LiveViewBridge(
            cfg, creds, command_handler=legacy_handler,
            client_factory=lambda *a, **k: client, cameras={"top": StaticCamera()},
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
            client.model = ("public/other-model", "joint")
            result = bridge._on_event(SimpleNamespace(value="start"))
            self.assertIn("not supported", result["error"])
            self.assertEqual(commands, [])
            self.assertEqual(bridge.model_state(), ("local/default-model", None))

            # The configured model with joint (or no) action space is what the fixed
            # station already runs, so it can start without controller support.
            client.model = ("local/default-model", "joint")
            self.assertEqual(bridge._on_event(SimpleNamespace(value="start")), {"state": "running"})
            self.assertEqual(commands, ["start"])
            self.assertEqual(bridge.model_state(), ("local/default-model", "joint"))
            self.assertTrue(
                self._wait(lambda: any(
                    call["model"] == ("local/default-model", "joint")
                    for call in client.streams_calls
                ))
            )

            # Same model but eef is not what the joint controller runs: refuse.
            client.model = ("local/default-model", "eef")
            result = bridge._on_event(SimpleNamespace(value="start"))
            self.assertIn("not supported", result["error"])
            self.assertEqual(commands, ["start"])
        finally:
            bridge.close()

    def test_model_fixed_true_does_not_call_get_model(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        client = FakeLiveClient(streams=[])
        client.model = ("public/other-model", "eef")
        bridge = LiveViewBridge(
            cfg, creds, command_handler=lambda command: {"ok": True, "state": "running"},
            client_factory=lambda *a, **k: client, cameras={"top": StaticCamera()},
        )
        bridge.start()
        try:
            self.assertTrue(self._wait(lambda: len(client.callbacks) == 1))
            self.assertEqual(bridge._on_event(SimpleNamespace(value="start")), {"state": "running"})
            self.assertEqual(client.get_model_calls, 0)
            self.assertEqual(bridge.model_state(), (cfg.policy.checkpoint or None, None))
        finally:
            bridge.close()

    def test_set_running_model_updates_reported_model(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        client = FakeLiveClient(streams=[])
        bridge = LiveViewBridge(
            cfg, creds, client_factory=lambda *a, **k: client, cameras={"top": StaticCamera()},
        )
        bridge.set_running_model("public/switched", "joint")
        self.assertEqual(bridge.model_state(), ("public/switched", "joint"))
        bridge._publish_once(client)
        self.assertEqual(client.streams_calls[-1]["model"], ("public/switched", "joint"))
        with self.assertRaises(ValueError):
            bridge.set_running_model("public/switched", "cartesian")
        # Empty checkpoint falls back to the configured model, action space resets.
        bridge.set_running_model("", None)
        self.assertEqual(bridge.model_state(), (cfg.policy.checkpoint or None, None))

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
            type="camera-plugin", role="top", width=640, height=360,
            lookat=[0.44, 0.0, 0.36], distance=1.0, azimuth=180.0, elevation=-30.0,
        )
        cfg.live.enabled = True
        cfg.live.cameras = ["top"]
        cfg.live.fps = 15
        cfg.live.relay_url = "http://127.0.0.1:8080"
        cfg.live.prompt = "bounce"
        cfg.driver.realtime = True
        data = config_to_dict(cfg)
        loaded = config_from_dict(data)
        self.assertEqual(loaded.live.cameras, ["top"])
        self.assertEqual(loaded.live.fps, 15)
        self.assertEqual(loaded.cameras["top"].azimuth, 180.0)
        self.assertTrue(loaded.driver.realtime)
        self.assertEqual(loaded.cameras["top"].type, "camera-plugin")

    def test_validation_rejects_bad_live_and_camera_config(self) -> None:
        cfg = StationConfig()
        cfg.live.fps = 0
        with self.assertRaises(ConfigError):
            config_from_dict(config_to_dict(cfg))

        cfg = StationConfig()
        cfg.live.cameras = ["missing"]
        with self.assertRaises(ConfigError):
            config_from_dict(config_to_dict(cfg))

    def test_model_fixed_false_round_trips_and_validates_companion_fields(self) -> None:
        cfg = StationConfig()
        cfg.live.enabled = True
        cfg.live.model_fixed = False
        cfg.live.model = "local/default-model"
        loaded = config_from_dict(config_to_dict(cfg))
        self.assertFalse(loaded.live.model_fixed)
        self.assertEqual(loaded.live.model, "local/default-model")
        self.assertTrue(capabilities(loaded)["supports_model_selection"])
        self.assertFalse(capabilities(loaded)["model_fixed"])
        self.assertFalse(capabilities(StationConfig())["supports_model_selection"])

        # A non-boolean model_fixed is rejected instead of being treated as truthy.
        bad = config_to_dict(StationConfig())
        bad["live"]["model_fixed"] = "false"
        with self.assertRaises(ConfigError):
            config_from_dict(bad)

        bad = config_to_dict(StationConfig())
        bad["live"]["face_blur"] = "yes"
        with self.assertRaises(ConfigError):
            config_from_dict(bad)

        bad = config_to_dict(StationConfig())
        bad["live"]["model"] = 123
        with self.assertRaises(ConfigError):
            config_from_dict(bad)

        # model_fixed=false needs a resolvable fallback model for Starts without a choice.
        bad = config_to_dict(StationConfig())
        bad["live"]["model_fixed"] = False
        bad["live"]["model"] = ""
        bad["policy"]["checkpoint"] = ""
        with self.assertRaises(ConfigError):
            config_from_dict(bad)

        # policy.checkpoint alone is an acceptable fallback.
        ok = config_to_dict(StationConfig())
        ok["live"]["model_fixed"] = False
        ok["live"]["model"] = ""
        ok["policy"]["checkpoint"] = "local/policy-fallback"
        self.assertTrue(config_from_dict(ok).live.model_fixed is False)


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
        cfg.cameras["top"] = CameraConfig(device="", role="top", type="fake")
        return cfg

    def test_start_and_reset_driver_state_and_live_updates(self) -> None:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        reset_calls: list[bool] = []

        class _Driver(FakeArmDriver):
            def local_state_parts(self):
                return {"aux_pos": 3, "aux_vel": 3}

            def read_local_state_parts(self, parts=None):
                return {"aux_pos": np.array([0.44, 0.0, 0.50]), "aux_vel": np.zeros(3)}

            def reset_episode(self):
                reset_calls.append(True)
                return True

        driver = _Driver(max_joint_speed=0.5)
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
            self.assertIn("aux_pos", service._state.available_parts())
            self.assertEqual(len(reset_calls), 1)
            self.assertTrue(created[0].updates)
            self.assertEqual(created[0].updates[-1]["status"], "running")
            self.assertTrue(service.snapshot()["live"]["enabled"])
            self.assertTrue(service.command("reset")["ok"])
            self.assertEqual(len(reset_calls), 2)
        finally:
            service.shutdown()
        self.assertTrue(created[0].closed)

    def test_live_starts_before_arm_and_keeps_publishing_arm_offline(self) -> None:
        cfg = self._cfg()
        cfg.driver.mode = "real"
        cfg.driver.plugin = ""
        cfg.cameras["top"] = CameraConfig(device="/dev/video0", role="top", type="fake")
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")

        class BrokenDriver(FakeArmDriver):
            def open(self) -> None:
                raise RuntimeError("serial port missing")

            def close(self) -> None:
                return None

        created: list[FakeBridge] = []

        def factory(service):
            bridge = FakeBridge(service)
            created.append(bridge)
            return bridge

        service = StationService(
            cfg,
            creds,
            client=FakePlatformClient(),
            driver=BrokenDriver(),
            policy_factory=lambda: (lambda obs: np.zeros(7)),
            live_enabled=True,
            live_bridge_factory=factory,
        )
        service.start()
        try:
            self.assertEqual(len(created), 1)
            self.assertIs(service.live, created[0])
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not created[0].updates:
                time.sleep(0.01)
            self.assertTrue(created[0].updates)
            self.assertEqual(created[0].updates[-1]["status"], "idle")
            self.assertIn("arm", created[0].updates[-1]["error"])
            res = service.command("start")
            self.assertFalse(res["ok"])
            self.assertIn("serial port missing", res["message"])
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                last = created[0].updates[-1]["error"] or ""
                if "serial port missing" in last:
                    break
                time.sleep(0.01)
            self.assertIn("serial port missing", created[0].updates[-1]["error"])
            self.assertTrue(service.snapshot()["platform"]["online"])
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
