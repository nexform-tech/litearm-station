from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from litearm_station.cli import main
from litearm_station.config import load_credentials, load_station_config


class MockPlatform:
    def __init__(self) -> None:
        self.devices: dict[str, dict] = {}
        self.register_calls = 0
        self.lease: tuple[str, str] | None = None
        self.heartbeats: list[str | None] = []
        platform = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence test server
                pass

            def _send(self, status: int, payload: dict) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _auth(self) -> bool:
                if not self.headers.get("Authorization", "").startswith("Bearer lta_test_"):
                    self._send(401, {"error": {"code": "invalid_api_key", "message": "bad key"}})
                    return False
                return True

            def _body(self) -> dict:
                length = int(self.headers.get("Content-Length", "0"))
                return json.loads(self.rfile.read(length)) if length else {}

            def do_GET(self):
                if not self._auth():
                    return
                path = urlparse(self.path).path
                if path == "/api/v1/me":
                    self._send(200, {
                        "key": {
                            "id": "key_1",
                            "name": "cli",
                            "prefix": "lta_test_xx",
                            "scopes": ["devices:read", "devices:write"],
                            "expires_at": None,
                            "created_at": "2026-12-30T00:00:00.000Z",
                        },
                        "tenant": {"id": "tnt_1", "name": "Demo", "slug": "demo"},
                        "limits": {"page_size_default": 50, "page_size_max": 100},
                    })
                    return
                if path == "/api/v1/devices":
                    self._send(200, {"data": list(platform.devices.values()), "next_cursor": None})
                    return
                if path.startswith("/api/v1/devices/"):
                    device_id = path.rsplit("/", 1)[-1]
                    for device in platform.devices.values():
                        if device["id"] == device_id:
                            self._send(200, device)
                            return
                    self._send(404, {"error": {"code": "not_found", "message": "no"}})
                    return
                self._send(404, {"error": {"code": "not_found", "message": "no"}})

            def do_POST(self):
                if not self._auth():
                    return
                path = urlparse(self.path).path
                body = self._body()
                if path == "/api/v1/devices/register":
                    platform.register_calls += 1
                    serial = body["serial"]
                    existing = next((d for d in platform.devices.values() if d["serial"] == serial), None)
                    device = existing or {
                        "id": f"dev_{len(platform.devices) + 1}",
                        "name": body.get("name", serial),
                        "serial": serial,
                        "model": body.get("model", "LiteArm V4"),
                        "status": "OFFLINE",
                        "last_seen_at": None,
                        "firmware_version": "",
                        "sdk_version": "",
                        "capabilities": body.get("capabilities"),
                        "registered_via": "api_key",
                        "created_at": "2026-12-30T00:00:00.000Z",
                    }
                    device.update({
                        "name": body.get("name", serial),
                        "model": body.get("model", "LiteArm V4"),
                        "capabilities": body.get("capabilities"),
                    })
                    platform.devices[device["id"]] = device
                    self._send(200, device)
                    return
                if path.endswith("/lease"):
                    session = body["session_id"]
                    if platform.lease and platform.lease[1] != session:
                        self._send(409, {"error": {"code": "conflict", "message": "held"}})
                        return
                    device_id = path.split("/")[-2]
                    platform.lease = (device_id, session)
                    self._send(200, {"device_id": device_id, "session_id": session,
                                     "expires_at": "2026-12-26T00:00:00.000Z",
                                     "fencing_token": 1})
                    return
                if path.endswith("/heartbeat"):
                    platform.heartbeats.append(body.get("status"))
                    device_id = path.split("/")[-2]
                    device = platform.devices.get(device_id)
                    if device is None:
                        device = {
                            "id": device_id,
                            "name": "Arm",
                            "serial": "S1",
                            "model": "LiteArm V4",
                            "status": body.get("status", "ONLINE"),
                            "last_seen_at": None,
                            "firmware_version": "",
                            "sdk_version": "",
                            "capabilities": None,
                            "created_at": "2026-12-30T00:00:00.000Z",
                        }
                    else:
                        device = {**device, "status": body.get("status", "ONLINE")}
                    self._send(200, device)
                    return
                self._send(404, {"error": {"code": "not_found", "message": "no"}})

            def do_DELETE(self):
                if not self._auth():
                    return
                path = urlparse(self.path).path
                if path.endswith("/lease"):
                    platform.lease = None
                    self._send(200, {"released": True})
                    return
                device_id = path.rsplit("/", 1)[-1]
                platform.devices.pop(device_id, None)
                self._send(200, {"id": device_id, "deleted": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.platform = MockPlatform()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._old_env = {k: os.environ.get(k) for k in ("LITEARM_HOME", "LITEARM_API_URL")}
        os.environ["LITEARM_HOME"] = str(self.tmp)
        os.environ.pop("LITEARM_API_URL", None)
        self.creds_path = self.tmp / "credentials"
        self.station_path = self.tmp / "station.yaml"

    def tearDown(self) -> None:
        self.platform.close()
        self._tmp.cleanup()
        for key, value in self._old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_login_setup_devices_doctor_and_dry_run(self) -> None:
        key = "lta_test_" + "x" * 43
        code, out, err = run_cli([
            "--credentials", str(self.creds_path),
            "auth", "login", "--api-key", key, "--api-url", self.platform.url,
        ])
        self.assertEqual(code, 0, err)
        self.assertIn("logged in", out)
        creds = load_credentials(self.creds_path)
        self.assertEqual(creds.api_key, key)
        self.assertEqual(creds.api_url, self.platform.url)

        code, out, err = run_cli([
            "--credentials", str(self.creds_path),
            "--config", str(self.station_path),
            "setup", "--serial", "LA4-T-001", "--name", "Test Arm",
            "--driver-mode", "fake", "--dry-run", "--dry-run-s", "0.05", "--yes", "--skip-auth",
        ])
        self.assertEqual(code, 0, err)
        self.assertIn("registered device dev_1", out)
        cfg = load_station_config(self.station_path)
        self.assertEqual(cfg.robot.id, "dev_1")
        self.assertEqual(cfg.robot.serial, "LA4-T-001")
        self.assertEqual(cfg.driver.mode, "fake")

        # Repeated setup upserts to the same device id.
        code, out, err = run_cli([
            "--credentials", str(self.creds_path),
            "--config", str(self.station_path),
            "setup", "--serial", "LA4-T-001", "--name", "Test Arm",
            "--driver-mode", "fake", "--yes", "--skip-auth",
        ])
        self.assertEqual(code, 0, err)
        self.assertIn("registered device dev_1", out)
        self.assertIn("registered_at=", out)
        self.assertIn("updated existing binding", out)
        self.assertEqual(self.platform.register_calls, 2)
        self.assertEqual(len(self.platform.devices), 1)

        code, out, err = run_cli([
            "--credentials", str(self.creds_path),
            "--config", str(self.station_path),
            "devices", "--json",
        ])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)[0]["id"], "dev_1")

        code, out, err = run_cli([
            "--credentials", str(self.creds_path),
            "--config", str(self.station_path),
            "doctor", "--skip-policy",
        ])
        self.assertEqual(code, 0, out + err)
        self.assertIn("[PASS] platform /me", out)
        self.assertIn("[PASS] device", out)

        code, out, err = run_cli([
            "--credentials", str(self.creds_path),
            "--config", str(self.station_path),
            "robot", "run", "--task", "dry", "--dry-run", "--duration-s", "0.05",
        ])
        self.assertEqual(code, 0, err)
        self.assertIn("read-only", out)

    def test_robot_up_and_down_against_platform(self) -> None:
        key = "lta_test_" + "y" * 43
        code, _, err = run_cli([
            "--credentials", str(self.creds_path),
            "auth", "login", "--api-key", key, "--api-url", self.platform.url,
        ])
        self.assertEqual(code, 0, err)
        code, _, err = run_cli([
            "--credentials", str(self.creds_path),
            "--config", str(self.station_path),
            "setup", "--serial", "LA4-T-002", "--driver-mode", "fake", "--yes", "--skip-auth",
        ])
        self.assertEqual(code, 0, err)

        # Write a config tuned for a short, fast test.
        cfg = load_station_config(self.station_path)
        cfg.station.heartbeat_interval_s = 0.05
        cfg.station.lease_ttl_s = 0.2
        cfg.station.heartbeat_timeout_s = 0.3
        from litearm_station.config import save_station_config

        save_station_config(cfg, self.station_path)

        code, out, err = run_cli([
            "--credentials", str(self.creds_path),
            "--config", str(self.station_path),
            "robot", "up", "--autostart", "--duration-s", "0.3", "--no-stdin",
            "--log-interval-s", "0.1",
        ])
        self.assertEqual(code, 0, out + err)
        self.assertIn("status=ONLINE", out)
        self.assertIn("OFFLINE", self.platform.heartbeats)
        self.assertIsNone(self.platform.lease)
        self.assertIsNone(self.platform.devices["dev_1"].get("control_session"))


if __name__ == "__main__":
    unittest.main()
