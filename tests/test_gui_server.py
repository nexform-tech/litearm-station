from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
except Exception:  # pragma: no cover - optional GUI extra not installed
    TestClient = None  # type: ignore
    WebSocketDisconnect = Exception  # type: ignore

from litearm_station.cameras.base import FakeCamera
from litearm_station.config import ArmConfig, CameraConfig, Credentials, StationConfig
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.server import create_app, origin_allowed, pick_free_http_port
from litearm_station.gui.service import StationService
from litearm_station.platform_client import PlatformApiError


class FakePlatformClient:
    def __init__(self) -> None:
        self.devices: dict[str, dict] = {}
        self.heartbeats: list[str | None] = []
        self.lease_session: str | None = None

    def register_device(self, serial, *, name=None, model=None, firmware_version=None,
                        sdk_version=None, capabilities=None, idempotency_key=None):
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
        self.heartbeats.append(status)
        return {"id": device_id, "status": status}

    def release_lease(self, device_id, session_id):
        if self.lease_session == session_id:
            self.lease_session = None
        return {"released": True}

    def me(self):
        return {"tenant": {"slug": "demo", "name": "Demo"}, "key": {"prefix": "lta_xxx", "scopes": ["devices:read"]}}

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
    cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
    cfg.driver.mode = "fake"
    cfg.station.control_hz = 50.0
    cfg.station.max_speed = 0.5
    cfg.station.heartbeat_interval_s = 0.05
    cfg.station.lease_ttl_s = 0.2
    cfg.station.heartbeat_timeout_s = 0.3
    cfg.cameras["overhead"] = CameraConfig(device="", role="overhead")
    return cfg


BASE_URL = "http://127.0.0.1:8765"


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class ServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.client = FakePlatformClient()
        self.driver = FakeArmDriver(max_joint_speed=0.5)
        self.service = StationService(
            make_cfg(),
            Credentials(api_key="lta_key_value_1234567890", api_url="https://platform.test"),
            cfg_path=self.tmp / "station.yaml",
            creds_path=self.tmp / "credentials",
            client=self.client,
            driver=self.driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
        )
        self.service.start()
        self.app = create_app(self.service, ui_dir=self.tmp / "no-ui", state_hz=50.0, camera_fps=50.0)
        self.http = TestClient(self.app, base_url=BASE_URL)

    def tearDown(self) -> None:
        self.http.close()
        self.service.shutdown()
        if self._old_home is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old_home
        self._tmp.cleanup()

    # -- helpers ---------------------------------------------------------------

    def _ws_until(self, ws, predicate, limit: int = 60):
        for _ in range(limit):
            msg = ws.receive_json()
            if predicate(msg):
                return msg
        raise AssertionError("expected frame not received")

    # -- HTTP ------------------------------------------------------------------

    def test_health_and_status(self) -> None:
        res = self.http.get("/api/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["ok"])
        self.assertFalse(body["ui"])
        self.assertTrue(body["connected"])
        self.assertEqual(body["state"], "idle")
        self.assertIn("version", body)

        status = self.http.get("/api/status").json()
        self.assertEqual(status["t"], "state")
        self.assertEqual(len(status["station"]["q"]), 7)
        self.assertEqual(status["platform"]["serial"], "LA4-A-001")

    def test_control_http_start_stop_estop(self) -> None:
        res = self.http.post("/api/control", json={"action": "start"})
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["ok"])
        self.assertEqual(self.http.get("/api/status").json()["station"]["state"], "running")
        res = self.http.post("/api/control", json={"action": "stop"})
        self.assertTrue(res.json()["ok"])
        self.assertEqual(self.http.get("/api/status").json()["station"]["state"], "safe_stop")
        res = self.http.post("/api/control", json={"action": "estop"})
        self.assertTrue(res.json()["ok"])
        bad = self.http.post("/api/control", json={"action": "dance"})
        self.assertEqual(bad.status_code, 400)

    def test_non_loopback_host_is_rejected(self) -> None:
        res = self.http.get("/api/health", headers={"Host": "evil.example"})
        self.assertEqual(res.status_code, 403)
        self.assertFalse(origin_allowed("http://evil.example", "evil.example"))
        self.assertFalse(origin_allowed("http://127.0.0.1:8765", "evil.example"))
        self.assertTrue(origin_allowed("", "127.0.0.1:8765"))
        self.assertTrue(origin_allowed("http://127.0.0.1:8765", "127.0.0.1:8765"))
        self.assertFalse(origin_allowed("http://evil.example", "127.0.0.1:8765"))

    def test_device_current_and_bind_endpoints(self) -> None:
        self.client.devices["dev_1"] = {"id": "dev_1", "serial": "LA4-A-001", "name": "Test Arm", "model": "LiteArm V4"}
        self.client.devices["dev_2"] = {"id": "dev_2", "serial": "LA4-B-002", "name": "Second Arm", "model": "LiteArm V4"}
        with patch.object(self.service, "_platform_client", lambda: self.client):
            current = self.http.get("/api/devices/current").json()
            self.assertTrue(current["checked"])
            self.assertTrue(current["consistent"])
            self.assertEqual(current["configured"]["id"], "dev_1")

            res = self.http.post("/api/devices/bind", json={"device_id": "dev_2"})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["ok"], body)
            self.assertEqual(body["device"]["id"], "dev_2")
            status = self.http.get("/api/status").json()
            self.assertEqual(status["platform"]["device_id"], "dev_2")
            self.assertEqual(status["platform"]["serial"], "LA4-B-002")
            self.assertEqual(status["platform"]["name"], "Second Arm")

            bad = self.http.post("/api/devices/bind", json={"device_id": ""})
            self.assertEqual(bad.status_code, 400)
            missing = self.http.post("/api/devices/bind", json={"device_id": "dev_missing"})
            self.assertEqual(missing.status_code, 404)

    def test_auth_status_devices_discovery(self) -> None:
        status = self.http.get("/api/auth/status").json()
        # The real platform URL is unreachable in tests; masking must still hold.
        self.assertTrue(status["configured"])
        self.assertNotIn("lta_key_value_1234567890", str(status))
        self.assertEqual(status["api_key"], "lta_ke...7890")
        self.client.devices["dev_1"] = {"id": "dev_1", "serial": "LA4-A-001", "status": "ONLINE"}
        with patch("litearm_station.gui.service.PlatformClient", lambda *a, **k: self.client):
            devices = self.http.get("/api/devices").json()
        self.assertEqual(devices["devices"][0]["id"], "dev_1")
        disc = self.http.get("/api/discovery").json()
        self.assertIn("serial_ports", disc)
        self.assertIn("cameras", disc)

    def test_auth_login_validation(self) -> None:
        with patch("litearm_station.gui.service.PlatformClient", lambda *a, **k: self.client):
            res = self.http.post("/api/auth/login", json={"api_key": "lta_new_key_abcdefghijkl", "api_url": "https://x.test"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["tenant"]["slug"], "demo")
        self.assertNotIn("lta_new_key_abcdefghijkl", res.text)
        bad = self.http.post("/api/auth/login", json={"api_key": ""})
        self.assertEqual(bad.status_code, 400)

    def test_config_get_update_and_validation(self) -> None:
        got = self.http.get("/api/config").json()
        self.assertEqual(got["config"]["robot"]["serial"], "LA4-A-001")
        self.assertEqual(got["credentials"]["api_key"], "lta_ke...7890")
        res = self.http.post("/api/config", json={"config": {"station": {"max_speed": 0.6}}})
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["saved"])
        self.assertEqual(self.http.get("/api/config").json()["config"]["station"]["max_speed"], 0.6)
        bad = self.http.post("/api/config", json={"config": {"station": {"max_speed": 9.0}}})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.service.cfg.station.max_speed, 0.6)

    def test_logs_and_export(self) -> None:
        self.http.post("/api/control", json={"action": "start"})
        logs = self.http.get("/api/logs", params={"limit": 50}).json()
        self.assertTrue(any(e["message"] == "started" for e in logs["entries"]))
        res = self.http.post("/api/export", json={"format": "csv", "source": "logs", "name": "s.csv"})
        self.assertEqual(res.status_code, 200)
        path = Path(res.json()["path"])
        self.assertTrue(path.exists())
        self.assertIn("started", path.read_text(encoding="utf-8"))
        state_export = self.http.post("/api/export", json={"format": "jsonl", "source": "state"})
        self.assertTrue(Path(state_export.json()["path"]).exists())

    def test_camera_mjpeg_stream(self) -> None:
        import asyncio

        fake = FakeCamera(name="overhead")

        async def first_chunk():
            started = {}
            chunks = []

            async def receive():
                await asyncio.Event().wait()

            async def send(message):
                if message["type"] == "http.response.start":
                    started["status"] = message["status"]
                    started["headers"] = dict(message.get("headers", []))
                elif message["type"] == "http.response.body" and message.get("body"):
                    chunks.append(message["body"])

            path = "/api/camera/overhead/mjpeg"
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": path,
                "raw_path": path.encode(),
                "query_string": b"",
                "root_path": "",
                "headers": [(b"host", b"127.0.0.1:8765")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8765),
            }
            task = asyncio.create_task(self.app(scope, receive, send))
            try:
                for _ in range(200):
                    if chunks:
                        break
                    await asyncio.sleep(0.01)
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:  # noqa: BLE001 - the stream is cancelled after one frame
                    pass
            return started.get("status", 0), started.get("headers", {}), b"".join(chunks)

        with patch(
            "litearm_station.cameras.manager.create_camera",
            lambda name, cfg, driver=None: fake,
        ):
            status, headers, chunk = asyncio.run(first_chunk())
        self.assertEqual(status, 200)
        self.assertIn(b"multipart/x-mixed-replace", headers.get(b"content-type", b""))
        self.assertIn(b"Content-Type: image/jpeg", chunk)
        self.assertIn(b"\xff\xd8", chunk)
        self.assertFalse(fake.opened)
        missing = self.http.get("/api/camera/nope/mjpeg")
        self.assertEqual(missing.status_code, 404)

    def test_ui_static_hosting_spa_fallback(self) -> None:
        ui = self.tmp / "ui-dist"
        (ui / "assets").mkdir(parents=True)
        (ui / "index.html").write_text("<html><body>LiteArm UI</body></html>", encoding="utf-8")
        (ui / "assets" / "app.js").write_text("console.log('ok')", encoding="utf-8")
        app = create_app(self.service, ui_dir=ui)
        http = TestClient(app, base_url=BASE_URL)
        try:
            self.assertTrue(http.get("/api/health").json()["ui"])
            self.assertIn("LiteArm UI", http.get("/").text)
            self.assertIn("LiteArm UI", http.get("/control").text)
            self.assertIn("console.log", http.get("/assets/app.js").text)
            self.assertEqual(http.get("/assets/missing.js").status_code, 404)
            self.assertEqual(http.get("/api/unknown").status_code, 404)
        finally:
            http.close()

    def test_pick_free_port_skips_busy_port(self) -> None:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen(1)
            used = busy.getsockname()[1]
            picked = pick_free_http_port("127.0.0.1", used, tries=5)
            self.assertNotEqual(picked, used)

    # -- WebSocket -------------------------------------------------------------

    def test_ws_hello_state_and_commands(self) -> None:
        headers = {"Host": "127.0.0.1:8765", "Origin": BASE_URL}
        with self.http.websocket_connect("/ws", headers=headers) as ws:
            hello = ws.receive_json()
            self.assertEqual(hello["t"], "hello")
            self.assertEqual(hello["protocol"], 1)
            state = self._ws_until(ws, lambda m: m.get("t") == "state")
            self.assertEqual(state["station"]["state"], "idle")

            ws.send_json({"t": "control", "action": "start"})
            ack = self._ws_until(ws, lambda m: m.get("t") == "ack")
            self.assertTrue(ack["ok"])
            running = self._ws_until(ws, lambda m: m.get("t") == "state" and m["station"]["state"] == "running")
            self.assertEqual(running["station"]["state"], "running")

            ws.send_json({"t": "control", "action": "estop"})
            self._ws_until(ws, lambda m: m.get("t") == "ack" and m.get("action") == "estop")
            stopped = self._ws_until(ws, lambda m: m.get("t") == "state" and m["station"]["state"] == "safe_stop")
            self.assertIn("estop", stopped["station"]["reason"])

            ws.send_json({"t": "bogus"})
            err = self._ws_until(ws, lambda m: m.get("t") == "error")
            self.assertEqual(err["code"], "invalid_command")

            ws.send_json({"t": "control", "action": "explode"})
            err = self._ws_until(ws, lambda m: m.get("t") == "error")
            self.assertEqual(err["code"], "invalid_command")

            ws.send_json({"t": "subscribe", "topics": ["log"]})
            sub = self._ws_until(ws, lambda m: m.get("t") == "subscribed")
            self.assertEqual(sub["topics"], ["log"])

    def test_ws_rejects_cross_origin_and_non_loopback(self) -> None:
        with self.assertRaises(WebSocketDisconnect):
            with self.http.websocket_connect(
                "/ws", headers={"Host": "127.0.0.1:8765", "Origin": "http://evil.example"}
            ):
                pass
        with self.assertRaises(WebSocketDisconnect):
            with self.http.websocket_connect("/ws", headers={"Host": "evil.example"}):
                pass
        # No Origin (non-browser local client) is allowed.
        with self.http.websocket_connect("/ws", headers={"Host": "127.0.0.1:8765"}) as ws:
            self.assertEqual(ws.receive_json()["t"], "hello")


if __name__ == "__main__":
    unittest.main()
