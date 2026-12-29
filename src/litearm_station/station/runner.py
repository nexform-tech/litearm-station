"""Robot run/up/down orchestration: local lock, platform lease/heartbeat, control loop.

The control loop and state machine live in ``gui.service.StationService`` so the
CLI and GUI share exactly one implementation; this module keeps the CLI-facing
``run_robot_up`` / ``run_robot_run`` / ``run_robot_down`` entry points and
signal/stdin glue unchanged.
"""

from __future__ import annotations

import fcntl
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import (
    Credentials,
    StationConfig,
    apply_credentials_to_env,
    capabilities,
    run_dir,
)
from ..drivers import create_driver
from ..gui.service import (
    CONTROL_ACTIONS,
    StationService,
    ball_in_range as _ball_in_range,
    close_policy as _close_policy,
    control_config as _control_config,
    create_policy,
    make_client as _make_client,
    policy_settings as _policy_settings,
    policy_summary as _policy_summary,
    require_device_id as _require_device_id,
    resolve_ready_center as _resolve_ready_center,
    resolve_span as _resolve_span,
)
from ..platform_client import PlatformApiError, PlatformClient, PlatformUnavailable
from .controller import StationController, StationState
from .tasks import make_task
from .errors import RunnerError
from .link import LinkConfig, PlatformLink

__all__ = [
    "LocalLock",
    "RunnerError",
    "create_policy",
    "read_lock_info",
    "run_dry_run",
    "run_robot_down",
    "run_robot_run",
    "run_robot_up",
]


# -- local single-controller lock -------------------------------------------------


def _lock_path(device_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (device_id or "local"))
    return run_dir() / f"{safe}.lock"


def read_lock_info(device_id: str) -> dict[str, Any] | None:
    path = _lock_path(device_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class LocalLock:
    """flock-based lock plus a JSON payload (pid, session_id, device_id)."""

    def __init__(self, device_id: str) -> None:
        self.path = _lock_path(device_id)
        self._handle = None

    def acquire(self, session_id: str, device_id: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            raw = handle.read()
            handle.close()
            try:
                info = json.loads(raw) if raw else {}
            except ValueError:
                info = {}
            raise RunnerError(
                f"another litearm process already controls this device "
                f"(pid={info.get('pid', '?')}, session={info.get('session_id', '?')})"
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "session_id": session_id, "device_id": device_id}))
        handle.flush()
        self._handle = handle

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            self.path.unlink()
        except OSError:
            pass
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None


# -- dry-run -----------------------------------------------------------------------


def run_dry_run(
    cfg: StationConfig,
    *,
    duration_s: float = 2.0,
    driver: Any = None,
    stdout: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Read joint state only; never commands motors or contacts the platform."""
    drv = driver or create_driver(cfg, read_only=True)
    drv.open()
    samples: list[np.ndarray] = []
    dq_samples: list[np.ndarray] = []
    period = 1.0 / cfg.station.control_hz
    try:
        deadline = time.monotonic() + max(0.0, duration_s)
        next_t = time.monotonic()
        while time.monotonic() < deadline:
            _, q, dq = drv.state()
            samples.append(np.asarray(q, dtype=float))
            dq_samples.append(np.asarray(dq, dtype=float))
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    finally:
        drv.close()
    if not samples:
        return {"samples": 0}
    q_arr = np.vstack(samples)
    dq_arr = np.vstack(dq_samples)
    result = {
        "samples": len(samples),
        "q_min": np.round(q_arr.min(axis=0), 5).tolist(),
        "q_max": np.round(q_arr.max(axis=0), 5).tolist(),
        "q_mean": np.round(q_arr.mean(axis=0), 5).tolist(),
        "max_abs_dq": round(float(np.max(np.abs(dq_arr))), 5),
    }
    stdout(
        f"[dry-run] samples={result['samples']} max|dq|={result['max_abs_dq']} rad/s "
        f"q_mean={result['q_mean']}"
    )
    stdout("[dry-run] read-only: no motor commands sent")
    return result


# -- robot up ----------------------------------------------------------------------


def _install_stop_signals(stop_event: threading.Event, command_queue: "queue.Queue[str]") -> dict:
    previous: dict[int, Any] = {}
    if threading.current_thread() is not threading.main_thread():
        return previous

    def _stop(signum, frame):
        stop_event.set()

    def _start(signum, frame):
        command_queue.put("start")

    for sig, handler in ((signal.SIGINT, _stop), (signal.SIGTERM, _stop)):
        previous[sig] = signal.getsignal(sig)
        signal.signal(sig, handler)
    if hasattr(signal, "SIGUSR1"):
        previous[signal.SIGUSR1] = signal.getsignal(signal.SIGUSR1)
        signal.signal(signal.SIGUSR1, _start)
    return previous


def _restore_signals(previous: dict) -> None:
    if threading.current_thread() is not threading.main_thread():
        return
    for sig, handler in previous.items():
        try:
            signal.signal(sig, handler)
        except (OSError, ValueError):
            pass


def _stdin_reader(command_queue: "queue.Queue[str]", stop_event: threading.Event) -> None:
    try:
        for line in sys.stdin:
            text = line.strip().lower()
            if text:
                command_queue.put(text)
            if stop_event.is_set():
                break
    except Exception:  # noqa: BLE001
        pass


def _log_line(prefix: str, msg: str, stdout: Callable[[str], None]) -> None:
    stdout(f"[{prefix}] {msg}")


def run_robot_up(
    cfg: StationConfig,
    creds: Credentials,
    *,
    client: PlatformClient | None = None,
    driver: Any = None,
    policy_factory: Callable[[], Any] | None = None,
    duration_s: float | None = None,
    autostart: bool = False,
    stdin_commands: bool = True,
    log_interval_s: float = 5.0,
    stop_event: threading.Event | None = None,
    stdout: Callable[[str], None] = print,
    live: bool | None = None,
) -> dict[str, Any]:
    """Stay online: acquire lease, heartbeat, accept start/stop/home/reset.

    Commands come from stdin (``start`` / ``stop`` / ``home`` / ``reset`` /
    ``quit``) and signals (SIGTERM/SIGINT = graceful down, SIGUSR1 = start).
    """
    apply_credentials_to_env(creds, cfg)
    _require_device_id(cfg)
    _make_client(cfg, creds, client)
    stop_event = stop_event or threading.Event()
    command_queue: "queue.Queue[str]" = queue.Queue()
    previous_signals = _install_stop_signals(stop_event, command_queue)
    reader = None
    if stdin_commands:
        reader = threading.Thread(
            target=_stdin_reader, args=(command_queue, stop_event), daemon=True
        )
        reader.start()

    service = StationService(
        cfg,
        creds,
        client=client,
        driver=driver,
        policy_factory=policy_factory,
        dry_run=False,
        local=False,
        log_category="robot up",
        on_log=lambda level, category, message: _log_line(category, message, stdout),
        log_interval_s=log_interval_s,
        session_prefix="up",
        live_enabled=live,
    )
    started_at = time.monotonic()
    try:
        service.start(autostart=autostart)
        while not stop_event.is_set():
            if duration_s is not None and time.monotonic() - started_at >= duration_s:
                break
            try:
                cmd = command_queue.get(timeout=0.05)
            except queue.Empty:
                if service._stop_event.is_set():
                    break
                continue
            if cmd in ("quit", "exit", "q"):
                stop_event.set()
            elif cmd == "status":
                link = service.link
                _log_line(
                    "robot up",
                    f"state={service.state_value} connected={link.connected if link else False} "
                    f"rtt={link.rtt_summary() if link else {}}",
                    stdout,
                )
            elif cmd in CONTROL_ACTIONS:
                service.command(cmd)
    finally:
        result = service.shutdown()
        _restore_signals(previous_signals)
    return result


# -- robot run ---------------------------------------------------------------------


def run_robot_run(
    cfg: StationConfig,
    creds: Credentials,
    task: str,
    *,
    dry_run: bool = False,
    duration_s: float = 2.0,
    max_s: float = 10.0,
    episodes: int = 1,
    client: PlatformClient | None = None,
    driver: Any = None,
    policy: Any = None,
    policy_factory: Callable[[], Any] | None = None,
    log_interval_s: float = 5.0,
    stop_event: threading.Event | None = None,
    stdout: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run one task (closed-loop bounce when a ball source is available)."""
    if dry_run:
        return run_dry_run(cfg, duration_s=duration_s, driver=driver, stdout=stdout)

    apply_credentials_to_env(creds, cfg)
    device_id = _require_device_id(cfg)
    api = _make_client(cfg, creds, client)
    session_id = f"run-{uuid.uuid4().hex}"
    arm_name, arm = cfg.primary_arm()
    ready = np.asarray(arm.home, dtype=np.float64).reshape(-1)

    lock = LocalLock(device_id)
    lock.acquire(session_id, device_id)
    stop_event = stop_event or threading.Event()
    previous_signals = _install_stop_signals(stop_event, queue.Queue())

    drv = driver or create_driver(cfg, read_only=False)
    pol = policy
    link = None
    controller = None
    exit_code = 0
    open_driver = False
    try:
        drv.open()
        open_driver = True
        arm_cfg = getattr(drv, "_arm_cfg", None)
        ready_center = _resolve_ready_center(cfg, arm_cfg)
        ctrl_cfg = _control_config(cfg, arm_cfg, int(ready.size))
        if pol is None:
            pol = policy_factory() if policy_factory else create_policy(cfg, creds, ready, ready_center)
        task = make_task(
            (cfg.robot.embodiment or "").strip(),
            joint_count=int(ready.size),
            ready=ready,
            ready_center=ready_center,
            observation_schema=cfg.policy.observation_schema,
            action_schema=cfg.policy.action_schema,
        )
        controller = StationController(
            drv,
            ready,
            ready_center,
            ctrl_cfg,
            policy=pol,
            dry_run=False,
            task=task,
            action_schema=cfg.policy.action_schema,
        )
        link = PlatformLink(
            api,
            device_id,
            session_id,
            LinkConfig(
                heartbeat_interval_s=cfg.station.heartbeat_interval_s,
                lease_ttl_s=cfg.station.lease_ttl_s,
                heartbeat_timeout_s=cfg.station.heartbeat_timeout_s,
            ),
            status="BUSY",
            firmware_version=cfg.robot.firmware_version,
            sdk_version=cfg.robot.sdk_version,
            capabilities=capabilities(cfg),
            on_disconnect=lambda reason: controller.emergency_stop(f"platform disconnect: {reason}"),
        )
        try:
            link.acquire()
        except PlatformApiError as exc:
            raise RunnerError(
                f"cannot control device {device_id}: {exc.status_code} {exc.code}: {exc.message}"
            ) from exc

        controller.start()
        _log_line("robot run", f"task={task!r} device={device_id} state=running", stdout)

        period = 1.0 / cfg.station.control_hz
        next_t = time.monotonic()
        started_at = next_t
        next_log = started_at + log_interval_s
        no_ball_since: float | None = None
        episode_done = 0

        while not stop_event.is_set():
            now = time.monotonic()
            if max_s > 0 and now - started_at >= max_s:
                _log_line("robot run", "max duration reached", stdout)
                break
            _, q, dq = drv.state()
            if drv.fault_reason:
                controller.emergency_stop(f"driver fault: {drv.fault_reason}")
                _log_line("robot run", f"fault: {drv.fault_reason}", stdout)
                break

            raw_ball = drv.ball_state()
            ball_pos, ball_vel = (None, None)
            if raw_ball is not None:
                ball_pos, ball_vel = _ball_in_range(
                    np.asarray(raw_ball[0], dtype=float),
                    np.asarray(raw_ball[1], dtype=float),
                    ready_center,
                    ctrl_cfg,
                )

            res = controller.tick(q, dq, ball_pos=ball_pos, ball_vel=ball_vel, now=now)
            drv.tick()

            if raw_ball is not None:
                if ball_pos is None:
                    if no_ball_since is None:
                        no_ball_since = now
                    elif now - no_ball_since > 0.5:
                        episode_done += 1
                        _log_line(
                            "robot run",
                            f"episode {episode_done} ended (ball out of range) "
                            f"state={controller.state.value}",
                            stdout,
                        )
                        break
                else:
                    no_ball_since = None

            link.set_status("BUSY")
            link.tick_once(now)
            if link.fatal_reason:
                _log_line("robot run", f"fatal platform error: {link.fatal_reason}", stdout)
                exit_code = 2
                break
            if controller.state == StationState.ERROR:
                _log_line("robot run", f"controller error: {controller.reason}", stdout)
                exit_code = 1
                break

            if now >= next_log:
                next_log = now + log_interval_s
                rtt = link.rtt_summary()
                pol_stats = _policy_summary(pol)
                msg = (
                    f"state={controller.state.value} ticks={controller.total_ticks} "
                    f"dropped={controller.dropped_frames} hb_rtt_p95={rtt['p95_ms']:.2f}ms"
                )
                if pol_stats is not None:
                    msg += (
                        f" policy_req={pol_stats['requests']} retries={pol_stats['retries']} "
                        f"failures={pol_stats['failures']} rtt_p50={pol_stats['rtt_p50_ms']:.2f}ms "
                        f"rtt_p95={pol_stats['rtt_p95_ms']:.2f}ms max={pol_stats['rtt_max_ms']:.2f}ms "
                        f"deadline_miss={pol_stats['deadline_miss_pct']:.1f}%"
                    )
                _log_line("robot run", msg, stdout)

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -period:
                next_t = time.monotonic()
    finally:
        if controller is not None and controller.state == StationState.RUNNING:
            try:
                controller.stop("run complete")
            except Exception as exc:  # noqa: BLE001
                print(f"[robot run] stop warning: {exc}", file=sys.stderr)
        elif controller is not None and controller.state == StationState.IDLE and open_driver:
            try:
                controller.home()
            except Exception as exc:  # noqa: BLE001
                print(f"[robot run] home warning: {exc}", file=sys.stderr)
        if link is not None:
            link.close("OFFLINE")
        if open_driver:
            try:
                drv.close()
            except Exception as exc:  # noqa: BLE001
                print(f"[robot run] driver close warning: {exc}", file=sys.stderr)
        _close_policy(pol)
        lock.release()
        _restore_signals(previous_signals)
        if controller is not None:
            _log_line("robot run", f"summary {controller.summary()}", stdout)
    return {
        "exit_code": exit_code,
        "session_id": session_id,
        "controller": controller.summary() if controller is not None else None,
        "link": {
            "heartbeats": link.heartbeats if link else 0,
            "rtt": link.rtt_summary() if link else {},
        },
        "policy": _policy_summary(pol),
    }


# -- robot down --------------------------------------------------------------------


def run_robot_down(
    cfg: StationConfig,
    creds: Credentials,
    *,
    timeout_s: float = 15.0,
    client: PlatformClient | None = None,
    stdout: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Gracefully stop the local robot session and make sure the platform is OFFLINE."""
    device_id = cfg.robot.id
    info = read_lock_info(device_id) if device_id else None
    result: dict[str, Any] = {"was_running": False, "signaled": False, "cleaned": False}
    if info is None:
        stdout("[robot down] no local robot session is running")
        return result

    pid = int(info.get("pid", 0) or 0)
    session_id = str(info.get("session_id", ""))
    if pid and pid != os.getpid() and _pid_alive(pid):
        result["was_running"] = True
        try:
            os.kill(pid, signal.SIGTERM)
            result["signaled"] = True
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not _pid_alive(pid) or read_lock_info(device_id) is None:
                break
            time.sleep(0.1)
        if _pid_alive(pid):
            stdout(f"[robot down] process {pid} did not exit within {timeout_s}s")
            result["exit_code"] = 1
            return result

    # Process is gone or the lock is stale: make sure the platform lease is released.
    if device_id and session_id:
        try:
            api = _make_client(cfg, creds, client)
            try:
                api.heartbeat(device_id, status="OFFLINE")
                result["heartbeat_offline"] = True
            except (PlatformApiError, PlatformUnavailable) as exc:
                result["heartbeat_error"] = str(exc)
            try:
                api.release_lease(device_id, session_id)
                result["lease_released"] = True
            except (PlatformApiError, PlatformUnavailable) as exc:
                result["lease_error"] = str(exc)
        except RunnerError as exc:
            result["platform_error"] = str(exc)
    stale = _lock_path(device_id)
    if stale.exists() and not (pid and _pid_alive(pid)):
        try:
            stale.unlink()
            result["cleaned"] = True
        except OSError:
            pass
    stdout(f"[robot down] {json.dumps(result, ensure_ascii=False)}")
    return result
