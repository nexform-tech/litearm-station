"""Resolve the assistant model endpoint and key from station config / credentials.

Production (platform mode) derives the OpenAI-compatible base URL from the existing
``gateway_url`` and authenticates with the device token in ``LITEARM_API_KEY``; the vendor
API key lives only on the platform. Direct vendor access remains available for local
development but must be enabled explicitly with ``assistant.allow_direct: true``.

Resolution order for the base URL (first match wins):
1. ``station.yaml`` -> ``assistant.base_url`` (explicit override)
2. environment ``LITEARM_ASSISTANT_URL``
3. ``credentials.resolved_gateway_url(cfg)`` + ``assistant.gateway_path``
4. none -> ``reason="endpoint_missing"``

Key resolution (``assistant.credential`` = ``auto | platform | assistant``):
- ``platform``: always ``LITEARM_API_KEY`` (device token).
- ``assistant``: ``LITEARM_ASSISTANT_API_KEY``; requires ``assistant.allow_direct: true``.
- ``auto``: derived gateway URL uses the device token; an explicit/env URL uses the
  direct key only when ``allow_direct`` is true and that key exists, otherwise the device
  token. With ``allow_direct: false`` the direct key is never read.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

DEFAULT_GATEWAY_PATH = "/v1/assistant"
VALID_CREDENTIALS = ("auto", "platform", "assistant")


@dataclass(frozen=True)
class AssistantEndpoint:
    base_url: str = ""
    api_key: str = ""
    mode: str = ""  # platform | direct | ""
    source: str = ""  # explicit | env | derived | ""
    reason: str = ""  # endpoint_missing | api_key_missing | invalid_credential | ""

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and not self.reason)


def normalize_gateway_path(path: str | None) -> str:
    raw = (path or "").strip() or DEFAULT_GATEWAY_PATH
    if not raw.startswith("/"):
        raw = "/" + raw
    return raw.rstrip("/") or DEFAULT_GATEWAY_PATH


def resolve_endpoint(
    cfg: object,
    creds: object | None,
    *,
    env: Mapping[str, str] | None = None,
) -> AssistantEndpoint:
    environ = os.environ if env is None else env
    acfg = getattr(cfg, "assistant", None)
    if acfg is None:
        return AssistantEndpoint(reason="disabled")

    explicit = str(getattr(acfg, "base_url", "") or "").strip()
    env_url = str(environ.get("LITEARM_ASSISTANT_URL", "") or "").strip()
    gateway = ""
    if creds is not None:
        resolver = getattr(creds, "resolved_gateway_url", None)
        if callable(resolver):
            try:
                gateway = str(resolver(cfg) or "").strip()
            except Exception:  # noqa: BLE001 - endpoint resolution must never crash the daemon
                gateway = ""
    path = normalize_gateway_path(getattr(acfg, "gateway_path", DEFAULT_GATEWAY_PATH))

    if explicit:
        base_url, source = explicit, "explicit"
    elif env_url:
        base_url, source = env_url, "env"
    elif gateway:
        base_url, source = gateway.rstrip("/") + path, "derived"
    else:
        base_url, source = "", ""

    if not base_url:
        return AssistantEndpoint(base_url="", source="", reason="endpoint_missing")

    allow_direct = bool(getattr(acfg, "allow_direct", False))
    credential = str(getattr(acfg, "credential", "auto") or "auto").strip().lower()
    if credential not in VALID_CREDENTIALS:
        return AssistantEndpoint(base_url=base_url, source=source, reason="invalid_credential")

    device_key = str(getattr(creds, "api_key", "") or "").strip() or str(
        environ.get("LITEARM_API_KEY", "") or ""
    ).strip()
    assistant_key = ""
    if allow_direct:
        assistant_key = str(getattr(creds, "assistant_api_key", "") or "").strip() or str(
            environ.get("LITEARM_ASSISTANT_API_KEY", "") or ""
        ).strip()

    if credential == "platform":
        mode, api_key = "platform", device_key
    elif credential == "assistant":
        if not allow_direct:
            return AssistantEndpoint(
                base_url=base_url, source=source, reason="direct_disabled"
            )
        mode, api_key = "direct", assistant_key
    else:  # auto
        if source == "derived":
            mode, api_key = "platform", device_key
        elif allow_direct and assistant_key:
            mode, api_key = "direct", assistant_key
        else:
            mode, api_key = "platform", device_key

    if not api_key:
        return AssistantEndpoint(base_url=base_url, source=source, mode=mode, reason="api_key_missing")
    return AssistantEndpoint(
        base_url=base_url, api_key=api_key, mode=mode, source=source, reason=""
    )
