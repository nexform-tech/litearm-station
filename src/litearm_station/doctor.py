"""`litearm doctor`: check credentials, platform, serial, cameras, policy endpoint, RTT."""

from __future__ import annotations

import time
from typing import Any, Callable

from .config import Credentials, StationConfig, build_policy_settings
from .discovery import discover_cameras, discover_serial_ports
from .platform_client import PlatformApiError, PlatformClient, PlatformUnavailable


def run_doctor(
    cfg: StationConfig,
    creds: Credentials,
    *,
    client: PlatformClient | None = None,
    stdout: Callable[[str], None] = print,
    skip_policy: bool = False,
) -> int:
    results: list[tuple[str, str, str]] = []

    def record(name: str, ok: bool, detail: str, *, warn_only: bool = False) -> None:
        level = "PASS" if ok else ("WARN" if warn_only else "FAIL")
        results.append((level, name, detail))
        stdout(f"[{level}] {name}: {detail}")

    record("credentials", creds.configured, "API key present" if creds.configured else "API key missing")

    record(
        "station config",
        bool(cfg.robot.serial and cfg.robot.id),
        f"device={cfg.robot.id or '-'} serial={cfg.robot.serial or '-'}",
        warn_only=bool(cfg.robot.serial),
    )

    api = client
    if creds.configured:
        try:
            api = api or PlatformClient(creds.resolved_api_url(cfg), creds.api_key, timeout=5.0)
            t0 = time.perf_counter()
            me = api.me()
            rtt = (time.perf_counter() - t0) * 1000.0
            tenant = me.get("tenant", {}).get("slug", "?")
            scopes = me.get("key", {}).get("scopes", [])
            record(
                "platform /me",
                True,
                f"tenant={tenant} scopes={scopes} rtt={rtt:.1f}ms",
            )
            if cfg.robot.id:
                try:
                    t0 = time.perf_counter()
                    device = api.get_device(cfg.robot.id)
                    rtt = (time.perf_counter() - t0) * 1000.0
                    record(
                        "device",
                        True,
                        f"{device.get('id')} status={device.get('status')} rtt={rtt:.1f}ms",
                    )
                except PlatformApiError as exc:
                    record("device", False, f"{exc.status_code} {exc.code}: {exc.message}")
        except PlatformUnavailable as exc:
            record("platform /me", False, f"unreachable: {exc}")
        except PlatformApiError as exc:
            record("platform /me", False, f"{exc.status_code} {exc.code}: {exc.message}")
    else:
        record("platform /me", False, "skipped: no API key", warn_only=True)

    ports = discover_serial_ports()
    record("serial ports", bool(ports), ", ".join(ports) if ports else "none found", warn_only=True)

    cameras = discover_cameras()
    record("cameras", bool(cameras), ", ".join(cameras) if cameras else "none found", warn_only=True)

    if not skip_policy and cfg.policy.backend == "platform":
        if not creds.configured:
            record("policy endpoint", False, "skipped: no API key", warn_only=True)
        else:
            try:
                from .gui.service import create_policy
                from .settings import ensure_dream_importable

                ensure_dream_importable()
                settings = build_policy_settings(cfg, creds)
                t0 = time.perf_counter()
                policy = create_policy(cfg, creds, _zeros(7), _zeros(3))
                close = getattr(policy, "close", None)
                if callable(close):
                    close()
                rtt = (time.perf_counter() - t0) * 1000.0
                record(
                    "policy endpoint",
                    True,
                    f"checkpoint={cfg.policy.checkpoint} gateway={settings.gateway_url} rtt={rtt:.1f}ms",
                )
            except Exception as exc:  # noqa: BLE001
                record("policy endpoint", False, f"{type(exc).__name__}: {exc}")

    failed = any(level == "FAIL" for level, _, _ in results)
    stdout(f"[doctor] {'FAILED' if failed else 'OK'} ({len(results)} checks)")
    return 1 if failed else 0


def _zeros(n: int):
    import numpy as np

    return np.zeros(n, dtype=np.float64)
