"""`litearm setup`: verify key, discover hardware, dry-run, register device, write config."""

from __future__ import annotations

import os
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from .config import (
    ArmConfig,
    CameraConfig,
    Credentials,
    DriverConfig,
    PolicyConfig,
    RobotConfig,
    StationConfig,
    StationSettings,
    capabilities,
    save_credentials,
    save_station_config,
    validate_station_config,
)
from .discovery import discover_cameras, discover_serial_ports
from .platform_client import PlatformApiError, PlatformClient, PlatformUnavailable

DEFAULT_MODEL = "LiteArm V4"


def default_serial() -> str:
    """Hostname fallback for the device serial.

    The serial is the device's unique binding key inside a tenant. Real hardware
    should pass a stable hardware serial (``--serial``) instead of relying on the
    hostname, otherwise a hostname change looks like a new device to the platform.
    """
    return socket.gethostname() or "litearm"


def parse_camera_specs(specs: list[str] | None) -> dict[str, CameraConfig]:
    cameras: dict[str, CameraConfig] = {}
    for spec in specs or []:
        if "=" in spec:
            name, device = spec.split("=", 1)
            name = name.strip()
            device = device.strip()
        else:
            name = f"camera{len(cameras) + 1}"
            device = spec.strip()
        if not name:
            raise ValueError(f"invalid camera spec: {spec!r}")
        cameras[name] = CameraConfig(device=device, role=name)
    return cameras


def build_setup_config(
    existing: StationConfig,
    *,
    serial: str | None = None,
    name: str | None = None,
    model: str | None = None,
    port: str | None = None,
    embodiment: str | None = None,
    checkpoint: str | None = None,
    driver_mode: str | None = None,
    cameras: dict[str, CameraConfig] | None = None,
    api_url: str = "",
    gateway_url: str = "",
    data_url: str = "",
    discovered_ports: list[str] | None = None,
) -> StationConfig:
    cfg = replace(
        existing,
        platform=replace(
            existing.platform,
            api_url=api_url or existing.platform.api_url,
            gateway_url=gateway_url or existing.platform.gateway_url,
            data_url=data_url or existing.platform.data_url,
        ),
        robot=replace(
            existing.robot,
            serial=serial or existing.robot.serial or default_serial(),
            name=name or existing.robot.name or "",
            model=model or existing.robot.model or DEFAULT_MODEL,
            embodiment=embodiment or existing.robot.embodiment,
        ),
        policy=replace(
            existing.policy,
            checkpoint=checkpoint or existing.policy.checkpoint,
        ),
        driver=replace(
            existing.driver,
            plugin="" if driver_mode else existing.driver.plugin,
            mode=driver_mode or existing.driver.mode,
        ),
    )
    if not cfg.robot.name:
        cfg.robot.name = f"LiteArm {cfg.robot.serial}"

    arms = dict(existing.arms)
    if not arms:
        arms["follower_l"] = ArmConfig()
    arm_name = sorted(arms)[0]
    arm = arms[arm_name]
    chosen_port = port or arm.port
    if not chosen_port and discovered_ports:
        chosen_port = discovered_ports[0]
    arms[arm_name] = replace(arm, port=chosen_port)
    cfg.arms = arms

    if cameras:
        cfg.cameras = cameras
    validate_station_config(cfg)
    return cfg


def register_device(
    client: PlatformClient,
    cfg: StationConfig,
    *,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Bind or refresh the device on the platform.

    Registration is already idempotent by ``tenant + serial`` on the platform, so
    the client does not send a random ``Idempotency-Key`` per call. A stable key
    would need to include the API key identity too; otherwise rotating the key
    with the same payload would replay the previous cached response and skip the
    binding-key update.
    """
    return client.register_device(
        cfg.robot.serial,
        name=cfg.robot.name,
        model=cfg.robot.model,
        firmware_version=cfg.robot.firmware_version or None,
        sdk_version=cfg.robot.sdk_version or None,
        capabilities=capabilities(cfg),
        idempotency_key=idempotency_key,
    )


def run_setup(
    *,
    existing: StationConfig,
    creds: Credentials,
    creds_path: Path | None,
    station_path: Path | None,
    client: PlatformClient | None = None,
    serial: str | None = None,
    name: str | None = None,
    model: str | None = None,
    port: str | None = None,
    embodiment: str | None = None,
    checkpoint: str | None = None,
    driver_mode: str | None = None,
    camera_specs: list[str] | None = None,
    dry_run: bool = False,
    dry_run_s: float = 0.5,
    save: bool = True,
    register: bool = True,
    discovered_ports: list[str] | None = None,
    discovered_cameras: list[str] | None = None,
    stdout: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Build, optionally dry-run, save, and register a station configuration."""
    ports = discovered_ports if discovered_ports is not None else discover_serial_ports()
    cams = discovered_cameras if discovered_cameras is not None else discover_cameras()
    if ports:
        stdout(f"[setup] serial ports: {', '.join(ports)}")
    else:
        stdout("[setup] no serial ports discovered")
    if cams:
        stdout(f"[setup] cameras: {', '.join(cams)}")

    camera_map = parse_camera_specs(camera_specs) if camera_specs else None
    api_url = creds.api_url or existing.platform.api_url
    gateway_url = creds.gateway_url or existing.platform.gateway_url
    data_url = creds.data_url or existing.platform.data_url
    cfg = build_setup_config(
        existing,
        serial=serial,
        name=name,
        model=model,
        port=port,
        embodiment=embodiment,
        checkpoint=checkpoint,
        driver_mode=driver_mode,
        cameras=camera_map,
        api_url=api_url,
        gateway_url=gateway_url,
        data_url=data_url,
        discovered_ports=ports,
    )

    dry_run_result = None
    if dry_run:
        from .drivers import create_driver
        from .station.runner import run_dry_run

        try:
            dry_run_result = run_dry_run(cfg, duration_s=dry_run_s, driver=create_driver(cfg, read_only=True), stdout=stdout)
        except Exception as exc:  # noqa: BLE001 - dry-run is a diagnostic step
            stdout(f"[setup] dry-run skipped/failed: {exc}")

    if save:
        save_station_config(cfg, station_path)
        stdout(f"[setup] wrote {station_path or 'station.yaml'}")

    registered = None
    if register:
        if not creds.api_key:
            raise PlatformApiError(401, "invalid_api_key", "API key is missing; run `litearm auth login` first")
        api = client or PlatformClient(creds.resolved_api_url(cfg), creds.api_key)
        previous_device_id = cfg.robot.id
        device = register_device(api, cfg)
        cfg.robot.id = str(device["id"])
        registered = device
        if save:
            save_station_config(cfg, station_path)
        stdout(
            f"[setup] registered device {device['id']} serial={device['serial']} "
            f"status={device.get('status', '?')} registered_at={device.get('registered_at') or '-'}"
        )
        if previous_device_id and previous_device_id == str(device["id"]):
            stdout("[setup] updated existing binding; device id and first binding time are unchanged")
        else:
            stdout("[setup] created binding; later re-binds keep the device id and first binding time")
        # First bind returns the device credential once; persist it so runtime calls (inference,
        # Live View, assistant chat) use the device-scoped token instead of the binding key.
        device_token = device.get("device_token")
        if isinstance(device_token, str) and device_token.strip():
            creds.api_key = device_token.strip()
            os.environ["LITEARM_API_KEY"] = creds.api_key
            if save and creds_path is not None:
                save_credentials(creds, creds_path)
            stdout("[setup] saved device credential for runtime (keeps binding scopes updated on rotate)")
    elif save and creds.api_key:
        save_credentials(creds, creds_path)
    return {"config": cfg, "device": registered, "dry_run": dry_run_result, "credentials": creds}
