"""`litearm doctor`: check credentials, platform, serial, cameras, policy endpoint, RTT."""

from __future__ import annotations

import time
from typing import Any, Callable

from .config import Credentials, StationConfig, build_policy_settings
from .discovery import discover_cameras, discover_serial_ports
from .platform_client import PlatformApiError, PlatformClient, PlatformUnavailable


def _check_model_contract(
    cfg: StationConfig,
    creds: Credentials,
    model_id: str,
    record: Callable[[str, bool, str], None],
) -> None:
    """Prints the ContractResolver preflight report for one model record."""
    try:
        from .cameras import CameraManager
        from .contract import ContractResolver
        from .drivers import create_driver
        from .settings import ensure_dream_importable
        from .station.state import StateResolver

        ensure_dream_importable()
        import dream  # noqa: F401
        from .config import build_policy_settings

        settings = build_policy_settings(cfg, creds)
        settings.apply_environment()
        import dream as dream_mod

        client = dream_mod.DreamClient(api_key=settings.api_key)
        try:
            models = client.get_models()
            matched = next((m for m in models if getattr(m, "id", None) == model_id), None)
            if matched is None:
                record("model contract", False, f"checkpoint {model_id!r} not in /v1/models")
                return
            drv = create_driver(cfg, read_only=True)
            drv.open()
            try:
                actuation = tuple(drv.actuation_spec())
                manager = CameraManager(cfg, driver=drv, background=False)
                state_resolver = StateResolver(drv, actuation=actuation)
                resolver = ContractResolver(cfg, drv, state_resolver, manager, actuation_spec=actuation)
                contract = getattr(matched, "embodiment_config", None)
                report = resolver.report(None, embodiment_config=contract)
                if report["ok"]:
                    record(
                        "model contract",
                        True,
                        f"{model_id}: parts={list(report['observation_parts'])} "
                        f"roles={report['video_roles']} "
                        f"available={report['available_state_parts']}",
                    )
                else:
                    record("model contract", False, "; ".join(report["errors"]))
                for warning in report["warnings"]:
                    stdout_detail = f"{model_id}: {warning}"
                    record("model contract warning", True, stdout_detail, warn_only=True)
                state_resolver.close()
                manager.close()
            finally:
                drv.close()
        finally:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        record("model contract", False, f"{type(exc).__name__}: {exc}")


def run_doctor(
    cfg: StationConfig,
    creds: Credentials,
    *,
    client: PlatformClient | None = None,
    stdout: Callable[[str], None] = print,
    skip_policy: bool = False,
    model: str | None = None,
    plugins: bool = False,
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

    from .cameras import available_camera_types

    camera_types = available_camera_types()
    unknown_cameras = sorted(
        f"{name}={cam.type}"
        for name, cam in cfg.cameras.items()
        if cam.type and cam.type not in camera_types
    )
    record(
        "camera types",
        not unknown_cameras,
        "ok" if not unknown_cameras else
        f"unknown camera type(s): {', '.join(unknown_cameras)}; available: {', '.join(camera_types)}. "
        "Install the driver plugin that provides the missing camera type.",
    )
    if plugins:
        from .drivers import discover_driver_plugins

        record(
            "plugins",
            True,
            f"drivers={sorted(discover_driver_plugins())} camera_types={camera_types}",
        )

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
                policy = create_policy(cfg, creds, _zeros(7))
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

    if model:
        _check_model_contract(cfg, creds, model, record)

    failed = any(level == "FAIL" for level, _, _ in results)
    stdout(f"[doctor] {'FAILED' if failed else 'OK'} ({len(results)} checks)")
    return 1 if failed else 0


def _zeros(n: int):
    import numpy as np

    return np.zeros(n, dtype=np.float64)
