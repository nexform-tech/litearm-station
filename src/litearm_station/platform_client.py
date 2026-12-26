"""Standard-library HTTP client for the platform machine API (``/api/v1``)."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping


class PlatformApiError(Exception):
    """A non-2xx platform response with the stable error envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        request_id: str | None = None,
        details: Any = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.status_code = status_code
        self.code = code
        self.message = message
        self.request_id = request_id
        self.details = details
        self.retry_after_s = retry_after_s


class PlatformUnavailable(Exception):
    """Network failure / timeout talking to the platform."""


@dataclass
class HttpResponse:
    status: int
    body: bytes
    headers: Mapping[str, str]

    def json(self) -> Any:
        if not self.body:
            return None
        return json.loads(self.body.decode("utf-8"))


# transport(method, url, headers, body_bytes, timeout) -> HttpResponse
Transport = Callable[[str, str, dict[str, str], bytes | None, float], HttpResponse]


def api_base(api_url: str) -> str:
    """Normalize a platform URL to its ``/api/v1`` base."""
    base = api_url.rstrip("/")
    if base.endswith("/api/v1"):
        return base
    return f"{base}/api/v1"


def _urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponse:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return HttpResponse(
                status=response.status,
                body=response.read(),
                headers=dict(response.headers.items()),
            )
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return HttpResponse(status=exc.code, body=raw, headers=dict(exc.headers.items()))
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
        raise PlatformUnavailable(f"{method} {url} failed: {exc}") from exc


class PlatformClient:
    """Tenant-scoped platform API client authenticated with an API key."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        *,
        timeout: float = 15.0,
        transport: Transport | None = None,
    ) -> None:
        if not api_url:
            raise ValueError("api_url is required")
        self.base_url = api_base(api_url)
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport or _urllib_transport

    # -- discovery -----------------------------------------------------------------

    def me(self) -> dict[str, Any]:
        return self._request("GET", "/me")

    def meta(self) -> dict[str, Any]:
        return self._request("GET", "/meta")

    # -- devices -------------------------------------------------------------------

    def list_devices(self, *, limit: int = 50, cursor: str | None = None) -> dict[str, Any]:
        query: dict[str, str] = {"limit": str(limit)}
        if cursor:
            query["cursor"] = cursor
        return self._request("GET", f"/devices?{urllib.parse.urlencode(query)}")

    def all_devices(self, *, limit: int = 100) -> list[dict[str, Any]]:
        devices: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            page = self.list_devices(limit=limit, cursor=cursor)
            devices.extend(page.get("data", []))
            cursor = page.get("next_cursor")
            if not cursor:
                return devices

    def get_device(self, device_id: str) -> dict[str, Any]:
        return self._request("GET", f"/devices/{_quote(device_id)}")

    def register_device(
        self,
        serial: str,
        *,
        name: str | None = None,
        model: str | None = None,
        firmware_version: str | None = None,
        sdk_version: str | None = None,
        capabilities: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"serial": serial}
        if name is not None:
            body["name"] = name
        if model is not None:
            body["model"] = model
        if firmware_version is not None:
            body["firmware_version"] = firmware_version
        if sdk_version is not None:
            body["sdk_version"] = sdk_version
        if capabilities is not None:
            body["capabilities"] = dict(capabilities)
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        return self._request("POST", "/devices/register", json_body=body, headers=headers)

    def delete_device(self, device_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/devices/{_quote(device_id)}")

    def heartbeat(
        self,
        device_id: str,
        *,
        status: str | None = None,
        firmware_version: str | None = None,
        sdk_version: str | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if status is not None:
            body["status"] = status
        if firmware_version is not None:
            body["firmware_version"] = firmware_version
        if sdk_version is not None:
            body["sdk_version"] = sdk_version
        if capabilities is not None:
            body["capabilities"] = dict(capabilities)
        return self._request("POST", f"/devices/{_quote(device_id)}/heartbeat", json_body=body)

    def acquire_lease(
        self, device_id: str, session_id: str, *, ttl_seconds: int | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"session_id": session_id}
        if ttl_seconds is not None:
            body["ttl_seconds"] = int(ttl_seconds)
        return self._request("POST", f"/devices/{_quote(device_id)}/lease", json_body=body)

    def release_lease(self, device_id: str, session_id: str) -> dict[str, Any]:
        query = urllib.parse.urlencode({"session_id": session_id})
        return self._request("DELETE", f"/devices/{_quote(device_id)}/lease?{query}")

    # -- plumbing ------------------------------------------------------------------

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        body = None
        request_headers = self._headers(headers)
        if json_body is not None:
            body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            request_headers["Content-Type"] = "application/json"
        response = self._transport(method, url, request_headers, body, self.timeout)
        if 200 <= response.status < 300:
            return response.json()
        retry_after = None
        for key, value in response.headers.items():
            if key.lower() == "retry-after":
                try:
                    retry_after = float(value)
                except ValueError:
                    retry_after = None
        try:
            payload = response.json()
            error = payload.get("error", {}) if isinstance(payload, dict) else {}
        except (ValueError, UnicodeDecodeError):
            error = {}
        raise PlatformApiError(
            response.status,
            str(error.get("code", "http_error")),
            str(error.get("message", response.body[:300].decode("utf-8", "replace"))),
            error.get("request_id"),
            error.get("details"),
            retry_after,
        )


def _quote(value: str) -> str:
    return urllib.parse.quote(value, safe="")
