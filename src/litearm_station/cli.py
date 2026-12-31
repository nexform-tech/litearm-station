"""`litearm` command line: auth, setup, devices, doctor, robot run|up|down."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .config import (
    ConfigError,
    Credentials,
    apply_credentials_to_env,
    default_credentials_path,
    default_station_path,
    load_credentials,
    load_station_config,
    save_credentials,
)
from .platform_client import PlatformApiError, PlatformClient, PlatformUnavailable

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_FATAL_PLATFORM = 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except (ConfigError, PlatformApiError, PlatformUnavailable, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001
        from .drivers.base import DriverError
        from .station.runner import RunnerError

        if isinstance(exc, (DriverError, RunnerError)):
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litearm",
        description="LiteArm client upper-computer: setup, device registration, robot run/up/down.",
    )
    parser.add_argument("--config", type=Path, default=None, help="station.yaml path")
    parser.add_argument("--credentials", type=Path, default=None, help="credentials file path")
    sub = parser.add_subparsers(dest="command", required=True)

    _auth(sub)
    _setup(sub)
    _devices(sub)
    _doctor(sub)
    _robot(sub)
    _gui(sub)
    _models(sub)
    _policy(sub)
    _calibrate(sub)
    return parser


def _auth(sub) -> None:
    auth = sub.add_parser("auth", help="Manage credentials")
    commands = auth.add_subparsers(dest="auth_command", required=True)

    login = commands.add_parser("login", help="Verify and save an API key")
    login.add_argument("--api-key", help="API key (default: LITEARM_API_KEY or interactive prompt)")
    login.add_argument("--api-url", help="Platform URL (e.g. https://platform.example.com)")
    login.add_argument("--gateway-url", help="Inference gateway URL")
    login.add_argument("--data-url", help="Data plane URL")
    login.add_argument("--no-verify", action="store_true", help="Save without calling /me")
    login.add_argument("--timeout", type=float, default=10.0)

    commands.add_parser("status", help="Show saved credentials (key masked)")


def _setup(sub) -> None:
    p = sub.add_parser("setup", help="Configure station and register the device")
    p.add_argument("--api-key")
    p.add_argument("--api-url")
    p.add_argument("--gateway-url")
    p.add_argument("--data-url")
    p.add_argument("--serial", help="Device serial (unique per tenant; keep it stable to preserve the binding time)")
    p.add_argument("--name", help="Device display name")
    p.add_argument("--model", help="Device model")
    p.add_argument("--port", help="Arm serial port (e.g. /dev/ttyACM0)")
    p.add_argument("--embodiment", help="Embodiment id")
    p.add_argument("--checkpoint", help="Inference checkpoint id")
    p.add_argument("--driver-mode", help="Override driver.mode (e.g. real/fake)")
    p.add_argument("--camera", action="append", help="Camera as NAME=DEVICE; repeatable")
    p.add_argument("--dry-run", action="store_true", help="Run the read-only joint dry-run step")
    p.add_argument("--dry-run-s", type=float, default=0.5)
    p.add_argument("--yes", action="store_true", help="Non-interactive")
    p.add_argument("--no-register", action="store_true", help="Do not call devices/register")
    p.add_argument("--no-save", action="store_true", help="Do not write station.yaml")
    p.add_argument("--skip-auth", action="store_true", help="Do not prompt for/verify API key")
    p.add_argument("--timeout", type=float, default=10.0)


def _devices(sub) -> None:
    p = sub.add_parser("devices", help="List devices in the key's tenant")
    p.add_argument("--json", action="store_true", dest="as_json")
    p.add_argument("--limit", type=int, default=100)


def _models(sub) -> None:
    p = sub.add_parser("models", help="List platform models")
    commands = p.add_subparsers(dest="models_command", required=True)
    listing = commands.add_parser("list", help="List models compatible with this station")
    listing.add_argument("--json", action="store_true", dest="as_json")
    listing.add_argument("--all", action="store_true", dest="all_models", help="Include other embodiments / non-servable models")


def _policy(sub) -> None:
    p = sub.add_parser("policy", help="Inspect and edit policy settings")
    commands = p.add_subparsers(dest="policy_command", required=True)
    pp = commands.add_parser("postprocess", help="Policy postprocess configuration and calibration")
    pp_commands = pp.add_subparsers(dest="postprocess_command", required=True)

    show = pp_commands.add_parser("show", help="Show effective postprocess, sources and warnings")
    show.add_argument("--json", action="store_true", dest="as_json")
    show.add_argument("--checkpoint", default=None)

    imp = pp_commands.add_parser("import", help="Import model postprocess defaults")
    imp.add_argument("--checkpoint", default=None)
    imp.add_argument("--write", action="store_true")

    setter = pp_commands.add_parser("set", help="Validate and write policy.postprocess to station.yaml")
    setter.add_argument("--ready", nargs="+", default=None)
    setter.add_argument("--span", nargs="+", default=None)
    setter.add_argument("--ema-alpha", type=float, default=None)
    setter.add_argument("--max-speed", type=float, default=None)
    setter.add_argument("--level-offset", nargs="+", default=None)

    cal = pp_commands.add_parser("calibrate", help="Measure level_offset on the robot")
    cal.add_argument("--duration", type=float, default=3.0)
    cal.add_argument("--checkpoint", default=None)
    cal.add_argument("--apply", action="store_true")
    cal.add_argument("--yes", action="store_true")

    reset = pp_commands.add_parser("reset", help="Remove device calibration / station.yaml fields")
    group = reset.add_mutually_exclusive_group()
    group.add_argument("--level-offset", action="store_true")
    group.add_argument("--all", action="store_true", dest="reset_all")


def _calibrate(sub) -> None:
    p = sub.add_parser("calibrate", help="Calibration tools")
    commands = p.add_subparsers(dest="calibrate_command", required=True)
    tcp = commands.add_parser("tcp", help="Show or set the EEF TCP offset")
    tcp.add_argument("--show", action="store_true")
    tcp.add_argument("--reset", action="store_true")
    tcp.add_argument("--xyz", nargs=3, type=float, default=None)
    tcp.add_argument("--rpy", nargs=3, type=float, default=None)
    tcp.add_argument("--yes", action="store_true")


def _doctor(sub) -> None:
    p = sub.add_parser("doctor", help="Check key, platform, hardware, policy endpoint, RTT")
    p.add_argument("--skip-policy", action="store_true")
    p.add_argument("--plugins", action="store_true", help="Show discovered driver/camera plugins")
    p.add_argument("--model", default="", help="Check a model's embodiment_config against this station")


def _robot(sub) -> None:
    robot = sub.add_parser("robot", help="Run the robot")
    commands = robot.add_subparsers(dest="robot_command", required=True)

    run = commands.add_parser("run", help="Run one task")
    run.add_argument("--task", required=True)
    run.add_argument("--dry-run", action="store_true", help="Read joints only, never drive motors")
    run.add_argument("--duration-s", type=float, default=2.0, help="Dry-run duration (seconds)")
    run.add_argument("--max-s", type=float, default=10.0, help="Max task duration (<=0 unlimited)")
    run.add_argument("--policy-backend", choices=["platform"])
    run.add_argument("--checkpoint", help="Checkpoint to run (default: policy.checkpoint)")
    run.add_argument("--action-space", choices=["joint", "eef"], help="Model action space")
    run.add_argument("--log-interval-s", type=float, default=5.0)

    up = commands.add_parser("up", help="Stay online: lease + heartbeat + accept commands")
    up.add_argument("--autostart", action="store_true", help="Start the policy immediately")
    up.add_argument("--duration-s", type=float, default=None)
    up.add_argument("--no-stdin", action="store_true", help="Do not read start/stop commands from stdin")
    up.add_argument("--log-interval-s", type=float, default=5.0)
    up.add_argument("--driver-mode", help="Override driver.mode (e.g. real/fake)")
    live_group = up.add_mutually_exclusive_group()
    live_group.add_argument("--live", dest="live", action="store_true", default=None,
                            help="Force Live View on (default: live.enabled in station.yaml)")
    live_group.add_argument("--no-live", dest="live", action="store_false",
                            help="Force Live View off")

    down = commands.add_parser("down", help="Gracefully stop the local robot session")
    down.add_argument("--timeout-s", type=float, default=15.0)

    log = commands.add_parser("log", help="Print the tail of the station log")
    log.add_argument("-n", type=int, default=40, help="Number of lines (default: 40)")

    report = commands.add_parser("report", help="Local preflight/report checks (PASS/PROBLEM)")
    report.add_argument("trace", nargs="?", default=None, help="Optional run trace (CSV/JSONL)")


def _gui(sub) -> None:
    p = sub.add_parser("gui", help="Launch the local GUI daemon (127.0.0.1 only)")
    p.add_argument("--http-port", type=int, default=None, help="preferred HTTP port on 127.0.0.1")
    p.add_argument("--no-open", action="store_true", help="serve HTTP/WS only; do not open a window")
    p.add_argument("--fake-driver", action="store_true", help="force driver.mode=fake")
    p.add_argument("--dry-run", action="store_true", help="read-only mode: reject motion commands")
    p.add_argument("--local", action="store_true", help="local mode: do not require a platform lease")
    p.add_argument("--ui-dir", default=None, help="built frontend directory")
    p.add_argument("--state-hz", type=float, default=None)
    p.add_argument("--camera-fps", type=float, default=None)
    p.add_argument("--log-interval-s", type=float, default=5.0)


def _paths(args) -> tuple[Path, Path]:
    creds_path = args.credentials or default_credentials_path()
    cfg_path = args.config or default_station_path()
    return creds_path, cfg_path


def _load(args) -> tuple[Credentials, object, Path, Path]:
    creds_path, cfg_path = _paths(args)
    creds = load_credentials(creds_path)
    cfg = load_station_config(cfg_path)
    return creds, cfg, creds_path, cfg_path


def _dispatch(args) -> int:
    if args.command == "auth":
        return _cmd_auth(args)
    if args.command == "setup":
        return _cmd_setup(args)
    if args.command == "devices":
        return _cmd_devices(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "robot":
        return _cmd_robot(args)
    if args.command == "gui":
        return _cmd_gui(args)
    if args.command == "models":
        return _cmd_models(args)
    if args.command == "policy":
        return _cmd_policy(args)
    if args.command == "calibrate":
        return _cmd_calibrate(args)
    raise SystemExit(f"unknown command: {args.command}")


# -- auth --------------------------------------------------------------------------


def _cmd_auth(args) -> int:
    creds_path, _ = _paths(args)
    creds = load_credentials(creds_path)
    if args.auth_command == "status":
        if not creds.configured:
            print("not logged in (no credentials file or API key)")
            return EXIT_ERROR
        masked = creds.api_key[:6] + "..." + creds.api_key[-4:] if len(creds.api_key) > 12 else "***"
        print(f"api_url={creds.resolved_api_url()}")
        print(f"gateway_url={creds.resolved_gateway_url()}")
        print(f"data_url={creds.resolved_data_url()}")
        print(f"api_key={masked}")
        print(f"credentials={creds_path}")
        return EXIT_OK

    key = (args.api_key or os.environ.get("LITEARM_API_KEY", "")).strip()
    if not key:
        if not sys.stdin.isatty():
            print("error: --api-key or LITEARM_API_KEY is required when not interactive", file=sys.stderr)
            return EXIT_ERROR
        key = getpass.getpass("API key (input hidden): ").strip()
    if not key:
        print("error: API key is empty", file=sys.stderr)
        return EXIT_ERROR

    api_url = (args.api_url or creds.api_url or os.environ.get("LITEARM_API_URL", "")).strip()
    gateway_url = (args.gateway_url or creds.gateway_url or "").strip()
    data_url = (args.data_url or creds.data_url or "").strip()
    new_creds = Credentials(
        api_key=key,
        api_url=api_url,
        gateway_url=gateway_url,
        data_url=data_url,
        assistant_api_key=creds.assistant_api_key,
    )
    resolved_api = new_creds.resolved_api_url()
    if not args.no_verify:
        client = PlatformClient(resolved_api, key, timeout=args.timeout)
        me = client.me()
        tenant = me.get("tenant", {})
        key_info = me.get("key", {})
        print(
            f"logged in: tenant={tenant.get('slug', '?')} "
            f"key={key_info.get('prefix', '?')} scopes={key_info.get('scopes', [])}"
        )
    path = save_credentials(new_creds, creds_path)
    print(f"saved credentials to {path}")
    return EXIT_OK


# -- setup -------------------------------------------------------------------------


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    answer = input(f"{label}{suffix}: ").strip()
    return answer or default


def _cmd_setup(args) -> int:
    from .discovery import discover_serial_ports
    from .setup import default_serial, run_setup

    creds, cfg, creds_path, cfg_path = _load(args)
    interactive = not args.yes and sys.stdin.isatty()
    if interactive:
        if not args.skip_auth and not (args.api_key or creds.api_key):
            key = getpass.getpass("API key (input hidden): ").strip()
            if key:
                args.api_key = key
        if not args.serial:
            args.serial = _prompt("Device serial", cfg.robot.serial or default_serial())
        if not args.name:
            args.name = _prompt("Device name", cfg.robot.name or f"LiteArm {args.serial}")
        ports = discover_serial_ports()
        if not args.port:
            hint = ", ".join(ports) if ports else "none discovered"
            args.port = _prompt(f"Arm serial port ({hint})", cfg.arms and next(iter(cfg.arms.values())).port or (ports[0] if ports else ""))
        if not args.driver_mode:
            args.driver_mode = _prompt("Driver mode (real/fake)", cfg.driver.mode)
        args.dry_run = True
    if args.api_key or args.api_url or args.gateway_url or args.data_url:
        creds = Credentials(
            api_key=(args.api_key or creds.api_key).strip(),
            api_url=(args.api_url or creds.api_url).strip(),
            gateway_url=(args.gateway_url or creds.gateway_url).strip(),
            data_url=(args.data_url or creds.data_url).strip(),
            assistant_api_key=creds.assistant_api_key,
        )
    if not args.skip_auth and creds.api_key:
        client = PlatformClient(creds.resolved_api_url(cfg), creds.api_key, timeout=args.timeout)
        me = client.me()
        print(
            f"[setup] key ok: tenant={me.get('tenant', {}).get('slug', '?')} "
            f"scopes={me.get('key', {}).get('scopes', [])}"
        )
    if creds.api_key and not args.no_save:
        save_credentials(creds, creds_path)
    result = run_setup(
        existing=cfg,
        creds=creds,
        creds_path=creds_path,
        station_path=cfg_path,
        serial=args.serial,
        name=args.name,
        model=args.model,
        port=args.port,
        embodiment=args.embodiment,
        checkpoint=args.checkpoint,
        driver_mode=args.driver_mode,
        camera_specs=args.camera,
        dry_run=args.dry_run,
        dry_run_s=args.dry_run_s,
        save=not args.no_save,
        register=not args.no_register,
    )
    final = result["config"]
    print("[setup] next steps:")
    print(f"  litearm robot run --task 'your-task' --dry-run --config {cfg_path}")
    print(f"  litearm robot up --config {cfg_path}")
    print(f"  litearm devices --config {cfg_path}")
    if final.robot.id:
        print(f"[setup] device id: {final.robot.id}")
    return EXIT_OK


# -- devices -----------------------------------------------------------------------


def _cmd_devices(args) -> int:
    creds, cfg, _, _ = _load(args)
    if not creds.configured:
        print("error: API key missing; run `litearm auth login`", file=sys.stderr)
        return EXIT_ERROR
    client = PlatformClient(creds.resolved_api_url(cfg), creds.api_key)
    devices = client.all_devices(limit=args.limit)
    if args.as_json:
        print(json.dumps(devices, ensure_ascii=False, indent=2))
        return EXIT_OK
    if not devices:
        print("no devices")
        return EXIT_OK
    print(f"{'ID':<20} {'STATUS':<8} {'SERIAL':<18} {'VIA':<8} {'LAST_SEEN':<26} NAME")
    for d in devices:
        print(
            f"{str(d.get('id', '')):<20} {str(d.get('status', '')):<8} "
            f"{str(d.get('serial', '')):<18} {str(d.get('registered_via', '')):<8} "
            f"{str(d.get('last_seen_at') or '-'):<26} {d.get('name', '')}"
        )
    return EXIT_OK


# -- doctor ------------------------------------------------------------------------


def _cmd_doctor(args) -> int:
    from .doctor import run_doctor

    creds, cfg, _, _ = _load(args)
    return run_doctor(
        cfg, creds, skip_policy=args.skip_policy, model=(args.model or None), plugins=bool(args.plugins)
    )


# -- robot -------------------------------------------------------------------------


def _cmd_robot(args) -> int:
    from .station.runner import run_robot_down, run_robot_run, run_robot_up

    creds, cfg, _, _ = _load(args)
    if args.robot_command == "down":
        result = run_robot_down(cfg, creds, timeout_s=args.timeout_s)
        return int(result.get("exit_code", EXIT_OK))
    if args.robot_command == "log":
        return _cmd_robot_log(args)
    if args.robot_command == "report":
        return _cmd_robot_report(args, cfg, creds)

    apply_credentials_to_env(creds, cfg)
    if getattr(args, "driver_mode", None):
        cfg.driver.plugin = ""
        cfg.driver.mode = args.driver_mode
    if args.robot_command == "run":
        if args.policy_backend:
            cfg.policy.backend = args.policy_backend
        if getattr(args, "checkpoint", None):
            cfg.policy.checkpoint = args.checkpoint
            if not cfg.live.model:
                cfg.live.model = args.checkpoint
        if getattr(args, "action_space", None):
            cfg.policy.action_space = args.action_space
        result = run_robot_run(
            cfg,
            creds,
            args.task,
            dry_run=args.dry_run,
            duration_s=args.duration_s,
            max_s=args.max_s,
            log_interval_s=args.log_interval_s,
        )
        return int(result.get("exit_code", EXIT_OK))
    if args.robot_command == "up":
        result = run_robot_up(
            cfg,
            creds,
            duration_s=args.duration_s,
            autostart=args.autostart,
            stdin_commands=not args.no_stdin,
            log_interval_s=args.log_interval_s,
            live=args.live,
        )
        return int(result.get("exit_code", EXIT_OK))
    raise SystemExit(f"unknown robot command: {args.robot_command}")


# -- robot log / report ------------------------------------------------------------


def _cmd_robot_log(args) -> int:
    home = os.environ.get("LITEARM_HOME", "~/.litearm")
    candidates = [
        Path(home).expanduser() / "logs" / "station.jsonl",
        Path(home).expanduser() / "station.log",
    ]
    log_dir = os.environ.get("LITEARM_LOG_DIR", "").strip()
    if log_dir:
        candidates.insert(0, Path(log_dir).expanduser() / "station.jsonl")
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        print("no station log found")
        return EXIT_OK
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    count = max(1, int(args.n))
    for line in lines[-count:]:
        print(line)
    return EXIT_OK


def _cmd_robot_report(args, cfg, creds) -> int:
    """Local PASS/PROBLEM checks (aligned with dreamcli robot report semantics)."""
    from .discovery import discover_cameras, discover_serial_ports
    from .drivers import discover_driver_plugins
    from .config import resolve_driver_plugin

    problems = 0

    def line(ok: bool, name: str, detail: str) -> None:
        nonlocal problems
        level = "PASS" if ok else "PROBLEM"
        if not ok:
            problems += 1
        print(f"[{level}] {name}: {detail}")

    line(bool(cfg.robot.id), "device", f"id={cfg.robot.id or '-'} serial={cfg.robot.serial or '-'}")
    plugin = resolve_driver_plugin(cfg.driver)
    available = discover_driver_plugins()
    line(plugin in available, "driver plugin", f"{plugin} ({'installed' if plugin in available else 'not installed'})")
    _, arm = cfg.primary_arm()
    line(bool(arm.home), "home pose", f"{len(arm.home)} joints")
    line(len(cfg.cameras) > 0, "cameras config", f"{list(cfg.cameras.keys()) or 'none'}")
    if plugin == "litearm":
        ports = discover_serial_ports()
        line(bool(ports or arm.port), "serial port", arm.port or (", ".join(ports) if ports else "none found"))
    if cfg.live.enabled:
        cams = discover_cameras() if any(c.type in ("", "v4l2") for c in cfg.cameras.values()) else []
        line(True, "live view", f"relay={cfg.live.relay_url or creds.resolved_gateway_url(cfg)} cameras={len(cfg.cameras)}")
    trace = getattr(args, "trace", None)
    if trace:
        path = Path(trace).expanduser()
        if not path.is_file():
            line(False, "trace", f"not found: {path}")
        else:
            rows = path.read_text(encoding="utf-8", errors="replace").splitlines()
            line(len(rows) > 0, "trace", f"{len(rows)} lines in {path}")
    print(f"[report] {'PROBLEM' if problems else 'PASS'} ({problems} problem(s))")
    return EXIT_ERROR if problems else EXIT_OK


# -- models / policy / calibrate ---------------------------------------------------


def _cmd_models(args) -> int:
    from .gui.service import StationService

    creds, cfg, creds_path, cfg_path = _load(args)
    if args.models_command == "list":
        service = StationService(
            cfg, creds, cfg_path=cfg_path, creds_path=creds_path, local=True, log_interval_s=3600.0
        )
        res = service.list_models(include_all=bool(args.all_models))
        if args.as_json:
            print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            return EXIT_OK if res.get("ok") else EXIT_ERROR
        if not res.get("ok"):
            err = res.get("error") or {}
            print(f"error: {err.get('type', 'error')}: {err.get('message', 'model list failed')}", file=sys.stderr)
            return EXIT_ERROR
        if not res.get("models"):
            print("no models")
            return EXIT_OK
        for item in res["models"]:
            mark = "*" if item.get("current") else " "
            status = "compatible" if item.get("compatible") else "incompatible"
            reasons = ("; ".join(item.get("reasons") or [])) if not item.get("compatible") else ""
            print(
                f"{mark} {item.get('id')} [{status}] embodiment={item.get('embodiment')} "
                f"action_space={item.get('action_space')} hz={item.get('action_hz')}"
                + (f" reasons={reasons}" if reasons else "")
            )
        return EXIT_OK
    raise SystemExit(f"unknown models command: {args.models_command}")


def _parse_float_list(values) -> list[float]:
    items: list[str] = []
    for value in values or ():
        items.extend(part for part in str(value).replace(",", " ").split() if part)
    return [float(part) for part in items]


def _cmd_policy(args) -> int:
    from .gui.service import StationService

    creds, cfg, creds_path, cfg_path = _load(args)
    if args.policy_command != "postprocess":
        raise SystemExit(f"unknown policy command: {args.policy_command}")
    command = args.postprocess_command
    applying = args.apply if command == "calibrate" else False
    _ = applying
    service = StationService(
        cfg, creds, cfg_path=cfg_path, creds_path=creds_path, local=True, log_interval_s=3600.0
    )
    if command == "show":
        info = service.postprocess_info(checkpoint=getattr(args, "checkpoint", None))
        if args.as_json:
            print(json.dumps(info, ensure_ascii=False, indent=2, default=str))
        else:
            eff = info.get("effective") or {}
            print(f"checkpoint: {info.get('checkpoint')}")
            print(f"enabled: {eff != {} or not info.get('errors')}")
            for key in ("window", "ema_alpha", "max_speed", "level_offset"):
                if key in eff:
                    print(f"{key}: {eff[key]}  (source: {(info.get('sources') or {}).get(key, '-')})")
            if not eff:
                print("(no postprocess configured)")
            defaults = info.get("model_defaults")
            print(f"model_defaults: {defaults if defaults is not None else '模型未声明 postprocess 默认值'}")
            cal = info.get("calibration") or {}
            if cal.get("present"):
                print(
                    f"device_calibration: valid={cal.get('valid')} calibrated_at={cal.get('calibrated_at')} "
                    f"checkpoint={cal.get('checkpoint')}"
                )
                if cal.get("invalid_reason"):
                    print(f"calibration_invalid: {cal.get('invalid_reason')}")
            else:
                print("device_calibration: none")
            for warning in info.get("warnings") or []:
                print(f"warning: {warning}")
            for err in info.get("errors") or []:
                print(f"error: {err}", file=sys.stderr)
        return EXIT_OK if info.get("ok") else EXIT_ERROR
    if command == "import":
        res = service.import_postprocess_defaults(args.checkpoint or None, write=bool(args.write))
        if args.as_json if hasattr(args, "as_json") else False:
            print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        if not res.get("ok"):
            print(f"error: {res.get('error')}", file=sys.stderr)
            return EXIT_ERROR
        print(f"model_defaults: {json.dumps(res.get('model_defaults'), ensure_ascii=False, default=str)}")
        if res.get("written"):
            print("written to station.yaml")
        elif not args.write:
            print("dry-run: pass --write to save into station.yaml")
        return EXIT_OK
    if command == "set":
        existing = dict(cfg.policy.postprocess) if isinstance(cfg.policy.postprocess, dict) else {}
        if args.ready is not None or args.span is not None:
            window = dict(existing.get("window") or {}) if isinstance(existing.get("window"), dict) else {}
            if args.ready is not None:
                window["ready"] = _parse_float_list(args.ready)
            if args.span is not None:
                window["span"] = _parse_float_list(args.span)
            existing["window"] = window
        if args.ema_alpha is not None:
            existing["ema_alpha"] = float(args.ema_alpha)
        if args.max_speed is not None:
            existing["max_speed"] = float(args.max_speed)
        if args.level_offset is not None:
            existing["level_offset"] = _parse_float_list(args.level_offset)
        info = service.update_postprocess(existing or None)
        print(json.dumps(info.get("effective"), ensure_ascii=False, indent=2, default=str))
        print(f"saved to {cfg_path}")
        return EXIT_OK
    if command == "calibrate":
        if not args.yes:
            if not sys.stdin.isatty():
                print("error: --yes is required for non-interactive calibration", file=sys.stderr)
                return EXIT_ERROR
            answer = input("Calibration will briefly hold the home/ready pose. Continue? [y/N]: ").strip().lower()
            if answer not in ("y", "yes"):
                print("aborted")
                return EXIT_ERROR
        service.start()
        try:
            res = service.calibrate_postprocess(
                duration_s=float(args.duration),
                apply=bool(args.apply),
                checkpoint=args.checkpoint or None,
            )
        finally:
            service.shutdown()
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        if not res.get("ok"):
            print(f"error: {res.get('error')}", file=sys.stderr)
            return EXIT_ERROR
        if not res.get("applied"):
            print("preview only: pass --apply to save the device calibration", file=sys.stderr)
        return EXIT_OK
    if command == "reset":
        removed = service.delete_postprocess_calibration()
        print(f"device calibration deleted={removed.get('deleted')}")
        if args.reset_all:
            service.update_postprocess(None)
            print("station.yaml policy.postprocess cleared")
        elif args.level_offset:
            existing = dict(cfg.policy.postprocess) if isinstance(cfg.policy.postprocess, dict) else {}
            existing.pop("level_offset", None)
            if existing:
                service.update_postprocess(existing)
            else:
                service.update_postprocess(None)
            print("station.yaml level_offset removed")
        return EXIT_OK
    raise SystemExit(f"unknown policy postprocess command: {command}")


def _cmd_calibrate(args) -> int:
    from .config import save_station_config, validate_station_config

    creds, cfg, creds_path, cfg_path = _load(args)
    _ = creds
    if args.calibrate_command != "tcp":
        raise SystemExit(f"unknown calibrate command: {args.calibrate_command}")
    eef = dict(cfg.policy.eef) if isinstance(cfg.policy.eef, dict) else {}
    tcp = dict(eef.get("tcp") or {"xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]})
    current_xyz = [float(v) for v in (tcp.get("xyz") or [0.0, 0.0, 0.0])]
    current_rpy = [float(v) for v in (tcp.get("rpy") or [0.0, 0.0, 0.0])]
    if args.reset:
        new_xyz, new_rpy = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    elif args.xyz is not None or args.rpy is not None:
        new_xyz = list(args.xyz) if args.xyz is not None else current_xyz
        new_rpy = list(args.rpy) if args.rpy is not None else current_rpy
        if not args.yes:
            if not sys.stdin.isatty():
                print("error: --yes is required to write TCP calibration", file=sys.stderr)
                return EXIT_ERROR
            answer = input(
                f"Write TCP xyz={new_xyz} rpy={new_rpy} to station.yaml? Confirm measured on the real gripper [y/N]: "
            ).strip().lower()
            if answer not in ("y", "yes"):
                print("aborted")
                return EXIT_ERROR
    else:
        new_xyz, new_rpy = current_xyz, current_rpy
    print(f"frame: {eef.get('frame', 'tool')}")
    print(f"tcp xyz (m): {current_xyz}")
    print(f"tcp rpy (rad): {current_rpy}")
    if args.show or (args.xyz is None and args.rpy is None and not args.reset):
        return EXIT_OK
    eef["tcp"] = {"xyz": [float(v) for v in new_xyz], "rpy": [float(v) for v in new_rpy]}
    cfg.policy.eef = eef
    validate_station_config(cfg)
    save_station_config(cfg, cfg_path)
    try:
        from .config import load_calibration, save_calibration

        device_id = (cfg.robot.id or cfg.robot.serial or "local").strip() or "local"
        cal = load_calibration(device_id)
        if isinstance(cal, dict) and "level_offset" in cal:
            cal["tcp"] = eef["tcp"]
            save_calibration(device_id, cal)
    except Exception:  # noqa: BLE001
        pass
    print(f"saved tcp xyz={new_xyz} rpy={new_rpy} to {cfg_path}")
    return EXIT_OK


# -- gui ---------------------------------------------------------------------------


def _cmd_gui(args) -> int:
    from .gui.__main__ import main as gui_main

    argv: list[str] = []
    if args.config:
        argv += ["--config", str(args.config)]
    if args.credentials:
        argv += ["--credentials", str(args.credentials)]
    if args.http_port is not None:
        argv += ["--http-port", str(args.http_port)]
    if args.no_open:
        argv.append("--no-open")
    if args.fake_driver:
        argv.append("--fake-driver")
    if args.dry_run:
        argv.append("--dry-run")
    if args.local:
        argv.append("--local")
    if args.ui_dir:
        argv += ["--ui-dir", str(args.ui_dir)]
    if args.state_hz is not None:
        argv += ["--state-hz", str(args.state_hz)]
    if args.camera_fps is not None:
        argv += ["--camera-fps", str(args.camera_fps)]
    if args.log_interval_s is not None:
        argv += ["--log-interval-s", str(args.log_interval_s)]
    return gui_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
