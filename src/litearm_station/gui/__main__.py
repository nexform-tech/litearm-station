"""``litearm-station-daemon`` entry point (also ``litearm gui``).

Binds 127.0.0.1 only, serves the built frontend (``ui/dist``), and opens a
pywebview window unless ``--no-open`` is given.  Closing the window exits the
process and releases the driver/camera/lock resources.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .. import __version__
from ..config import (
    ConfigError,
    default_credentials_path,
    default_station_path,
    load_credentials,
    load_station_config,
)
from .server import (
    DEFAULT_CAMERA_FPS,
    DEFAULT_HTTP_PORT,
    DEFAULT_STATE_HZ,
    create_app,
    pick_free_http_port,
    resolve_ui_dir,
)
from .service import StationService, default_gui_policy_factory, resolve_ready_center
from .window import APP_NAME, WindowUnavailable, make_save_dialog, run_window

STARTUP_TIMEOUT_S = 15.0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litearm-station-daemon",
        description="LiteArm station local GUI daemon (127.0.0.1 only)",
    )
    parser.add_argument("--config", type=Path, default=None, help="station.yaml path")
    parser.add_argument("--credentials", type=Path, default=None, help="credentials file path")
    parser.add_argument(
        "--http-port",
        type=int,
        default=_env_int("LITEARM_GUI_PORT", DEFAULT_HTTP_PORT),
        help="preferred HTTP port on 127.0.0.1 (auto-increments when busy)",
    )
    parser.add_argument("--no-open", action="store_true", help="serve HTTP/WS only; do not open a window")
    parser.add_argument("--fake-driver", action="store_true", help="force driver.mode=fake (no hardware)")
    parser.add_argument("--dry-run", action="store_true", help="read-only mode: reject all motion commands")
    parser.add_argument("--local", action="store_true", help="explicit local mode: do not require a platform lease")
    parser.add_argument("--ui-dir", default=None, help="built frontend directory (default: ui/dist)")
    parser.add_argument("--state-hz", type=float, default=_env_float("LITEARM_STATE_HZ", DEFAULT_STATE_HZ))
    parser.add_argument("--camera-fps", type=float, default=_env_float("LITEARM_CAMERA_FPS", DEFAULT_CAMERA_FPS))
    parser.add_argument("--log-interval-s", type=float, default=5.0)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _wait_for_stop() -> None:
    stop = threading.Event()

    def _handler(signum, frame):
        stop.set()

    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass
    try:
        while not stop.is_set():
            stop.wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = args.config or default_station_path()
    creds_path = args.credentials or default_credentials_path()
    try:
        creds = load_credentials(creds_path)
        cfg = load_station_config(cfg_path)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.fake_driver:
        cfg.driver.plugin = ""
        cfg.driver.mode = "fake"

    service_holder: dict[str, StationService] = {}

    def policy_factory(*, selection=None):
        svc = service_holder["service"]
        _, arm = cfg.primary_arm()
        controller = svc.controller
        ready = (
            np.asarray(controller.ready, dtype=float)
            if controller is not None
            else np.asarray(arm.home, dtype=float)
        )
        arm_cfg = getattr(svc.driver, "_arm_cfg", None)
        return default_gui_policy_factory(
            cfg,
            creds,
            ready,
            resolve_ready_center(cfg, arm_cfg),
            selection,
            actuation_spec=getattr(svc, "_actuation", None),
            action_width=(controller.action_dim if controller is not None else None),
            camera_manager=getattr(svc, "_camera_manager", None),
        )

    service = StationService(
        cfg,
        creds,
        cfg_path=cfg_path,
        creds_path=creds_path,
        dry_run=args.dry_run,
        local=args.local,
        policy_factory=policy_factory,
        session_prefix="gui",
        log_category="station",
        log_interval_s=args.log_interval_s,
    )
    service_holder["service"] = service
    try:
        service.start()
    except Exception as exc:  # noqa: BLE001 - keep the server up so the UI can fix config/login
        service.note_error(str(exc))
        service.log.log("error", "station", f"service start failed: {exc}")
        print(f"[litearm-station-daemon] warning: service start failed: {exc}", file=sys.stderr)

    ui_dir = resolve_ui_dir(args.ui_dir)
    app = create_app(service, ui_dir=ui_dir, state_hz=args.state_hz, camera_fps=args.camera_fps)
    try:
        port = pick_free_http_port("127.0.0.1", args.http_port)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        service.shutdown()
        return 1
    url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws"
    print(f"[litearm-station-daemon] listening on {url}  (WebSocket: {ws_url})", flush=True)
    if ui_dir is None:
        print(
            "[litearm-station-daemon] UI not built: run `pnpm install && pnpm build` in "
            "litearm-station/ui or pass --ui-dir (API still available)",
            flush=True,
        )

    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="litearm-station-http", daemon=True)
    thread.start()
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        print("[litearm-station-daemon] error: HTTP server did not start", file=sys.stderr)
        server.should_exit = True
        thread.join(timeout=3.0)
        service.shutdown()
        return 1

    title = f"{APP_NAME} - {cfg.robot.name}" if cfg.robot.name else APP_NAME
    try:
        if args.no_open:
            _wait_for_stop()
        else:
            def _on_window(window, webview):
                service.save_dialog = make_save_dialog(window, webview)

            try:
                run_window(url, title=title, on_window=_on_window)
            except WindowUnavailable as exc:
                print(
                    f"[litearm-station-daemon] warning: {exc}; "
                    f"falling back to --no-open, open {url} in a browser",
                    file=sys.stderr,
                    flush=True,
                )
                _wait_for_stop()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        service.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
