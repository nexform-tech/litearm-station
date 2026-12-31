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
                from .perception import close_state_providers, load_state_providers

                providers = []
                try:
                    providers = load_state_providers(cfg, driver=drv)
                except Exception as exc:  # noqa: BLE001
                    record("perception providers", False, str(exc))
                state_resolver = StateResolver(drv, actuation=actuation, providers=providers)
                for warning in state_resolver.load_warnings:
                    record("state provider warning", True, warning, warn_only=True)
                resolver = ContractResolver(cfg, drv, state_resolver, manager, actuation_spec=actuation)
                contract = getattr(matched, "embodiment_config", None)
                space = "joint"
                if isinstance(contract, dict):
                    try:
                        from .station.tasks import parse_action_spans

                        if any(
                            name == "eef_xyz" or name.endswith("_eef_xyz")
                            for name, _s, _e in parse_action_spans(contract)
                        ):
                            space = "eef"
                    except Exception:  # noqa: BLE001
                        pass
                if space == "eef":
                    get_solver = getattr(drv, "pose_ik_solver", None)
                    solver = None
                    if callable(get_solver):
                        try:
                            solver = get_solver()
                        except Exception:  # noqa: BLE001
                            solver = None
                    if solver is not None and isinstance(contract, dict):
                        try:
                            from .station.eef import EefStateProvider, EefToJointMap
                            from .station.tasks import parse_action_spans

                            mapper = EefToJointMap(
                                solver,
                                actuation,
                                action_spans=parse_action_spans(contract),
                                eef_cfg=getattr(cfg.policy, "eef", None),
                            )
                            state_resolver.add_provider(EefStateProvider(drv, mapper))
                        except Exception as exc:  # noqa: BLE001
                            record("eef state", False, str(exc))
                report = resolver.report(
                    None,
                    embodiment_config=contract,
                    model=matched,
                    action_space=space,
                    action_hz=getattr(matched, "action_hz", None) or cfg.policy.action_hz,
                )
                if report["ok"]:
                    record(
                        "model contract",
                        True,
                        f"{model_id}: action_space={space} parts={list(report['observation_parts'])} "
                        f"action_parts={report.get('action_parts')} roles={report['video_roles']} "
                        f"available={report['available_state_parts']}",
                    )
                else:
                    record("model contract", False, "; ".join(report["errors"]))
                for warning in report["warnings"]:
                    stdout_detail = f"{model_id}: {warning}"
                    record("model contract warning", True, stdout_detail, warn_only=True)
                if space == "eef":
                    get_solver = getattr(drv, "pose_ik_solver", None)
                    solver = None
                    if callable(get_solver):
                        try:
                            solver = get_solver()
                        except Exception:  # noqa: BLE001
                            solver = None
                    if solver is None:
                        record("eef ik", False, "driver has no local pose_ik_solver; EEF action_space unavailable")
                    else:
                        frames = list(getattr(solver, "frames", ()) or ())
                        record(
                            "eef ik",
                            True,
                            f"local pose IK frames={frames} default={getattr(solver, 'default_frame', None)} "
                            f"configured frame={cfg.policy.eef.get('frame', 'tool') if isinstance(cfg.policy.eef, dict) else 'tool'}",
                        )
                # postprocess diagnostics
                try:
                    from .config import resolve_postprocess, video_role_map
                    from .policy_client import fetch_contract_extras, fetch_trained_inputs, trained_input_warnings

                    extras = fetch_contract_extras(settings, model_id)
                    defaults = extras.get("postprocess") if isinstance(extras, dict) else None
                    names = [getattr(a, "name", str(a)) for a in actuation]
                    limits = [[float(a.lower), float(a.upper)] for a in actuation]
                    resolved = resolve_postprocess(
                        cfg,
                        actuators=names,
                        limits=limits,
                        checkpoint=model_id,
                        model_defaults=defaults if isinstance(defaults, dict) else None,
                        device_id=(cfg.robot.id or cfg.robot.serial or "local"),
                    )
                    if resolved["errors"]:
                        record("postprocess", False, "; ".join(resolved["errors"]))
                    else:
                        record(
                            "postprocess",
                            True,
                            f"effective={resolved['effective']} sources={resolved['sources']} "
                            f"model_defaults={'yes' if resolved['model_defaults'] else 'none'} "
                            f"calibrated_at={resolved['calibrated_at'] or '-'}",
                        )
                    for warning in resolved["warnings"]:
                        record("postprocess warning", True, warning, warn_only=True)
                    trained = fetch_trained_inputs(settings, model_id)
                    if trained:
                        role_map = video_role_map(cfg)
                        camera_sizes = {}
                        for role, cam_name in role_map.items():
                            cam = cfg.cameras.get(cam_name)
                            if cam is not None:
                                camera_sizes[role] = (int(cam.width), int(cam.height))
                        for warning in trained_input_warnings(
                            trained, model_id, camera_sizes=camera_sizes, prompt=cfg.live.prompt
                        ):
                            record("trained_inputs", True, warning, warn_only=True)
                except Exception as exc:  # noqa: BLE001
                    record("postprocess", False, f"{type(exc).__name__}: {exc}")
                close_state_providers(providers)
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
        from .perception import STATION_STATE_PROVIDER_REGISTRY

        record(
            "plugins",
            True,
            f"drivers={sorted(discover_driver_plugins())} camera_types={camera_types} "
            f"state_providers={sorted(STATION_STATE_PROVIDER_REGISTRY)}",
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
