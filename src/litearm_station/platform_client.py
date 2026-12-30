"""Thin adapter over the vendored, OpenAPI-generated platform API client (``/api/v1``).

The HTTP paths, query parameters, request/response schemas and generated models are not
hand-written here: they come from ``contracts/platform-openapi.json`` and the vendored
``_vendor/litearm_platform_generated`` package copied from the platform repository.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ._vendor.litearm_platform_generated import (
    GeneratedApiError,
    GeneratedClient,
    ModelValidationError,
)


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
        self._generated = GeneratedClient(self.base_url, self._send)

    # -- transport adapter ---------------------------------------------------------

    def _send(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, bytes, Mapping[str, str]]:
        request_headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        request_headers.update(headers)
        response = self._transport(
            method, url, request_headers, body, self.timeout
        )
        return response.status, response.body, response.headers

    def _call(self, operation_id: str, **kwargs: Any) -> Any:
        try:
            return self._generated.call(operation_id, **kwargs)
        except GeneratedApiError as error:
            retry_after = None
            for key, value in error.headers.items():
                if key.lower() == "retry-after":
                    try:
                        retry_after = float(value)
                    except ValueError:
                        retry_after = None
            try:
                payload = json.loads(error.body.decode("utf-8")) if error.body else {}
                envelope = payload.get("error", {}) if isinstance(payload, dict) else {}
            except (ValueError, UnicodeDecodeError):
                envelope = {}
            raise PlatformApiError(
                error.status,
                str(envelope.get("code", "http_error")),
                str(envelope.get("message", error.body[:300].decode("utf-8", "replace"))),
                envelope.get("request_id"),
                envelope.get("details"),
                retry_after,
            ) from None
        except ModelValidationError as error:
            raise PlatformApiError(
                502,
                "invalid_response",
                f"platform response does not match OpenAPI schema: {error}",
            ) from None

    # -- discovery -----------------------------------------------------------------

    def me(self) -> dict[str, Any]:
        return self._call("me")

    def meta(self) -> dict[str, Any]:
        return self._call("meta")

    # -- devices -------------------------------------------------------------------

    def list_devices(self, *, limit: int = 50, cursor: str | None = None) -> dict[str, Any]:
        return self._call("list_devices", query={"limit": limit, "cursor": cursor})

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
        return self._call("get_device", path_params={"id": device_id})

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
        return self._call("register_device", json_body=body, headers=headers)

    def delete_device(self, device_id: str) -> dict[str, Any]:
        return self._call("delete_device", path_params={"id": device_id})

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
        return self._call("heartbeat", path_params={"id": device_id}, json_body=body)

    def acquire_lease(
        self, device_id: str, session_id: str, *, ttl_seconds: int | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"session_id": session_id}
        if ttl_seconds is not None:
            body["ttl_seconds"] = int(ttl_seconds)
        return self._call("acquire_lease", path_params={"id": device_id}, json_body=body)

    def release_lease(self, device_id: str, session_id: str) -> dict[str, Any]:
        return self._call(
            "release_lease",
            path_params={"id": device_id},
            query={"session_id": session_id},
        )
