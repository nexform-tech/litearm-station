from __future__ import annotations

import json
import unittest

from litearm_station.platform_client import (
    HttpResponse,
    PlatformApiError,
    PlatformClient,
    api_base,
)


class FakeTransport:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, str, dict, bytes | None]] = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, dict(headers), body))
        return self.handler(method, url, headers, body)


def json_response(status: int, payload: dict) -> HttpResponse:
    return HttpResponse(status=status, body=json.dumps(payload).encode(), headers={})


class PlatformClientTest(unittest.TestCase):
    def test_api_base_normalizes(self) -> None:
        self.assertEqual(api_base("http://host:3000"), "http://host:3000/api/v1")
        self.assertEqual(api_base("http://host:3000/"), "http://host:3000/api/v1")
        self.assertEqual(api_base("http://host:3000/api/v1"), "http://host:3000/api/v1")

    def test_register_device_sends_auth_and_idempotency(self) -> None:
        def handler(method, url, headers, body):
            assert method == "POST"
            assert url == "https://platform.test/api/v1/devices/register"
            assert headers["Authorization"] == "Bearer lta_key"
            assert headers["Idempotency-Key"] == "reg-1"
            payload = json.loads(body)
            assert payload["serial"] == "LA4-A-001"
            assert payload["capabilities"] == {"driver": "litearm"}
            return json_response(200, {
                    "id": "dev_1",
                    "name": "A",
                    "serial": "LA4-A-001",
                    "model": "LiteArm V4",
                    "status": "OFFLINE",
                    "last_seen_at": None,
                    "firmware_version": "",
                    "sdk_version": "",
                    "capabilities": None,
                    "created_at": "2026-12-30T00:00:00.000Z",
                })

        transport = FakeTransport(handler)
        client = PlatformClient("https://platform.test", "lta_key", transport=transport)
        device = client.register_device(
            "LA4-A-001",
            name="A",
            capabilities={"driver": "litearm"},
            idempotency_key="reg-1",
        )
        self.assertEqual(device["id"], "dev_1")

    def test_register_device_omits_idempotency_header_without_key(self) -> None:
        def handler(method, url, headers, body):
            assert method == "POST"
            assert url == "https://platform.test/api/v1/devices/register"
            assert headers["Authorization"] == "Bearer lta_key"
            assert "Idempotency-Key" not in headers
            return json_response(200, {
                    "id": "dev_1",
                    "name": "A",
                    "serial": "LA4-A-001",
                    "model": "LiteArm V4",
                    "status": "OFFLINE",
                    "last_seen_at": None,
                    "firmware_version": "",
                    "sdk_version": "",
                    "capabilities": None,
                    "created_at": "2026-12-30T00:00:00.000Z",
                })

        transport = FakeTransport(handler)
        client = PlatformClient("https://platform.test", "lta_key", transport=transport)
        device = client.register_device("LA4-A-001", name="A")
        self.assertEqual(device["id"], "dev_1")

    def test_lease_and_delete(self) -> None:
        def handler(method, url, headers, body):
            if method == "POST" and url.endswith("/devices/dev_1/lease"):
                assert json.loads(body) == {"session_id": "session-1", "ttl_seconds": 15}
                return json_response(
                    200,
                    {
                        "device_id": "dev_1",
                        "session_id": "session-1",
                        "expires_at": "2026-12-30T00:00:30.000Z",
                        "fencing_token": 1,
                    },
                )
            if method == "DELETE" and "/devices/dev_1/lease?" in url:
                assert "session_id=session-1" in url
                return json_response(200, {"device_id": "dev_1", "released": True})
            if method == "DELETE" and url.endswith("/devices/dev_1"):
                return json_response(200, {"id": "dev_1", "deleted": True})
            if method == "GET" and url.endswith("/me"):
                return json_response(
                    200,
                    {
                        "key": {
                            "id": "key_1",
                            "name": "k",
                            "prefix": "lta_test",
                            "scopes": ["devices:read"],
                            "expires_at": None,
                            "created_at": "2026-12-30T00:00:00.000Z",
                        },
                        "tenant": {"id": "tnt_1", "name": "T", "slug": "t"},
                        "limits": {"page_size_default": 50, "page_size_max": 100},
                    },
                )
            return json_response(404, {"error": {"code": "not_found", "message": "no"}})

        client = PlatformClient("https://platform.test", "lta_key", transport=FakeTransport(handler))
        self.assertEqual(client.acquire_lease("dev_1", "session-1", ttl_seconds=15)["session_id"], "session-1")
        self.assertTrue(client.release_lease("dev_1", "session-1")["released"])
        self.assertTrue(client.delete_device("dev_1")["deleted"])
        self.assertEqual(client.me()["tenant"]["slug"], "t")

    def test_error_envelope_raises_platform_api_error(self) -> None:
        def handler(method, url, headers, body):
            return HttpResponse(
                409,
                json.dumps(
                    {
                        "error": {
                            "code": "conflict",
                            "message": "Device is controlled by another session",
                            "request_id": "req_1",
                            "details": {"expires_at": "2026-12-26T00:00:00.000Z"},
                        }
                    }
                ).encode(),
                headers={"Retry-After": "1"},
            )

        client = PlatformClient("https://platform.test", "lta_key", transport=FakeTransport(handler))
        with self.assertRaises(PlatformApiError) as raised:
            client.acquire_lease("dev_1", "session-1")
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.code, "conflict")
        self.assertEqual(raised.exception.request_id, "req_1")
        self.assertEqual(raised.exception.retry_after_s, 1.0)

    def test_all_devices_follows_cursor(self) -> None:
        pages = {
            "": {"data": [{"id": "dev_1"}], "next_cursor": "c1"},
            "c1": {"data": [{"id": "dev_2"}], "next_cursor": None},
        }

        def handler(method, url, headers, body):
            if "cursor=c1" in url:
                return json_response(200, pages["c1"])
            return json_response(200, pages[""])

        client = PlatformClient("https://platform.test", "lta_key", transport=FakeTransport(handler))
        self.assertEqual([d["id"] for d in client.all_devices()], ["dev_1", "dev_2"])


if __name__ == "__main__":
    unittest.main()
