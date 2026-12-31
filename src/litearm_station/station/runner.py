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

from ..cameras import CameraManager
from ..config import (
    Credentials,
    StationConfig,
    apply_credentials_to_env,
    capabilities,
    run_dir,
)
from ..contract import ContractResolver, ready_vector
from ..drivers import create_driver
from ..gui.service import (
    CONTROL_ACTIONS,
    StationService,
    close_policy as _close_policy,
    control_config as _control_config,
    create_policy,
    make_client as _make_client,
    policy_settings as _policy_settings,
    policy_summary as _policy_summary,
    require_device_id as _require_device_id,
)
from ..platform_client import PlatformApiError, PlatformClient, PlatformUnavailable
from ..policy_client import PolicyFatal
from ..station.policy import PolicyCompatibilityError
from ..station.state import StateResolver
from .controller import StationController, StationState
from .tasks import legacy_embodiment_config, make_task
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
            if hasattr(drv, "read_actuation"):
                _, q, dq = drv.read_actuation()
            else:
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


class _ReadOnlyActuationProxy:
    """Delegates reads/ticks to a driver but swallows every motion command."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.blocked_writes = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def write_actuation(self, target, *, now=None) -> None:
        self.blocked_writes += 1

    def command(self, q_target) -> None:
        self.blocked_writes += 1

    def ramp_to(self, q_goal, max_vel: float = 0.35, settle_s: float = 0.3) -> None:
        self.blocked_writes += 1

    def ramp_to_actuation(self, target, max_vel: float = 0.35, settle_s: float = 0.3) -> None:
        self.blocked_writes += 1

    def torque_off(self) -> None:
        return None

    def estop(self) -> None:
        return None


def _run_robot_run_dry(
    cfg: StationConfig,
    creds: Credentials,
    task: str,
    *,
    duration_s: float,
    driver: Any,
    policy: Any,
    policy_factory: Callable[[], Any] | None,
    stdout: Callable[[str], None],
) -> dict[str, Any]:
    """``robot run --dry-run``: call the real model, never write motors.

    Falls back to joint-only read-only sampling when the policy endpoint is not
    reachable (offline CLI use).
    """
    try:
        drv = driver or create_driver(cfg, read_only=True)
        proxy = _ReadOnlyActuationProxy(drv)
        state_resolver = None
        camera_manager = None
        pol = None
        drv.open()
        try:
            arm_cfg = getattr(drv, "_arm_cfg", None)
            _, arm = cfg.primary_arm()
            actuation = tuple(drv.actuation_spec())
            ready_actuation = ready_vector(
                drv, actuation, arm.home, gripper_home=getattr(arm, "gripper_home", None)
            )
            joint_count = sum(1 for a in actuation if getattr(a, "kind", "joint") == "joint")
            ctrl_cfg = _control_config(cfg, arm_cfg, joint_count)
            camera_manager = CameraManager(cfg, driver=drv, background=True)
            from ..perception import close_state_providers as _close_providers, load_state_providers

            providers = load_state_providers(cfg, driver=drv)
            state_resolver = StateResolver(drv, actuation=actuation, providers=providers)
            pol = policy or (policy_factory() if policy_factory else create_policy(
                cfg,
                creds,
                ready_actuation,
                actuation_spec=actuation,
                action_width=len(actuation),
                camera_manager=camera_manager,
                driver=drv,
            ))
            task_obj = make_task(
                (cfg.robot.embodiment or "").strip(),
                joint_count=joint_count,
                observation_schema=cfg.policy.observation_schema,
                action_schema=cfg.policy.action_schema,
                embodiment_config=cfg.policy.embodiment_config,
                action_width=len(actuation),
            )
            controller = StationController(
                proxy,
                ready_actuation,
                ctrl_cfg,
                policy=pol,
                dry_run=False,
                task=task_obj,
                state_resolver=state_resolver,
                actuation_spec=actuation,
                action_schema=cfg.policy.action_schema,
                action_dim=len(actuation),
            )
            if getattr(pol, "action_space", "joint") == "eef" and getattr(pol, "eef_mapper", None) is not None:
                from .eef import EefStateProvider

                state_resolver.add_provider(EefStateProvider(proxy, pol.eef_mapper))
            resolver = ContractResolver(
                cfg, proxy, state_resolver, camera_manager, actuation_spec=actuation, ready=ready_actuation
            )
            contract = getattr(pol, "embodiment_config", None)
            if not isinstance(contract, dict):
                contract = cfg.policy.embodiment_config if isinstance(cfg.policy.embodiment_config, dict) else None
            if not isinstance(contract, dict):
                contract = legacy_embodiment_config(
                    cfg.policy.observation_schema,
                    cfg.policy.action_schema,
                    len(actuation),
                    joint_count=joint_count,
                )
            result = resolver.preflight(
                pol,
                embodiment_config=contract,
                action_space=getattr(pol, "action_space", "joint") or "joint",
                action_hz=getattr(pol, "action_hz", None) or cfg.policy.action_hz,
            )
            extra_required = getattr(pol, "required_state_parts", None)
            if callable(extra_required):
                extra_required = extra_required()
            if extra_required:
                missing = state_resolver.missing_parts(list(extra_required))
                if missing:
                    result.errors.append(f"missing state part(s) {missing}")
                    result.ok = False
            for warning in result.warnings:
                _log_line("dry-run", f"contract: {warning}", stdout)
            if not result.ok:
                raise PolicyCompatibilityError("; ".join(result.errors))
            controller.set_policy(pol)
            try:
                state_resolver.reset_episode()
            except Exception:  # noqa: BLE001
                pass
            controller.start()
            period = 1.0 / cfg.station.control_hz
            started = time.monotonic()
            next_t = started
            ticks = 0
            while time.monotonic() - started < max(0.0, duration_s):
                now = time.monotonic()
                _, pos, vel = drv.read_actuation() if hasattr(drv, "read_actuation") else drv.state()
                res = controller.tick(pos, vel, now=now)
                drv.tick()
                ticks += 1
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(min(delay, 0.05))
            try:
                controller.stop("dry-run complete")
            except Exception:  # noqa: BLE001
                pass
            calls = int(getattr(getattr(pol, "stats", None), "requests", 0) or 0)
            _log_line(
                "dry-run",
                f"ticks={ticks} policy_calls={calls} writes_blocked={proxy.blocked_writes} "
                "read-only: no motor commands sent",
                stdout,
            )
            return {
                "exit_code": 0,
                "mode": "model",
                "ticks": ticks,
                "samples": ticks,
                "policy_calls": calls,
                "writes_blocked": proxy.blocked_writes,
                "controller": controller.summary(),
                "policy": _policy_summary(pol),
            }
        finally:

            if "providers" in locals():
                _close_providers(providers)
            if camera_manager is not None:
                try:
                    camera_manager.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                drv.close()
            except Exception:  # noqa: BLE001
                pass
            _close_policy(pol)
    except Exception as exc:  # noqa: BLE001 - offline dry-run falls back to joint sampling
        _log_line(
            "dry-run",
            f"model dry-run unavailable ({type(exc).__name__}: {exc}); joint-only read-only dry-run",
            stdout,
        )
        return run_dry_run(cfg, duration_s=duration_s, driver=driver, stdout=stdout)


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
    """Run one task closed-loop with the configured driver and policy."""
    if dry_run:
        return _run_robot_run_dry(
            cfg,
            creds,
            task,
            duration_s=duration_s,
            driver=driver,
            policy=policy,
            policy_factory=policy_factory,
            stdout=stdout,
        )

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
    state_resolver = None
    camera_manager = None
    exit_code = 0
    open_driver = False
    try:
        drv.open()
        open_driver = True
        arm_cfg = getattr(drv, "_arm_cfg", None)
        actuation = tuple(drv.actuation_spec())
        ready_actuation = ready_vector(
            drv, actuation, arm.home, gripper_home=getattr(arm, "gripper_home", None)
        )
        joint_count = sum(1 for a in actuation if getattr(a, "kind", "joint") == "joint")
        ctrl_cfg = _control_config(
            cfg,
            arm_cfg,
            joint_count,
            actuators=[str(getattr(a, "name", f"actuator{i}")) for i, a in enumerate(actuation)],
            limits=[[float(a.lower), float(a.upper)] for a in actuation],
            checkpoint=cfg.policy.checkpoint,
        )
        camera_manager = CameraManager(cfg, driver=drv, background=True)
        from ..perception import close_state_providers as _close_providers, load_state_providers

        providers = load_state_providers(cfg, driver=drv)
        state_resolver = StateResolver(drv, actuation=actuation, providers=providers)
        if pol is None:
            pol = policy_factory() if policy_factory else create_policy(
                cfg,
                creds,
                ready_actuation,
                actuation_spec=actuation,
                action_width=len(actuation),
                camera_manager=camera_manager,
                driver=drv,
            )
        task = make_task(
            (cfg.robot.embodiment or "").strip(),
            joint_count=joint_count,
            observation_schema=cfg.policy.observation_schema,
            action_schema=cfg.policy.action_schema,
            embodiment_config=cfg.policy.embodiment_config,
            action_width=len(actuation),
        )
        controller = StationController(
            drv,
            ready_actuation,
            ctrl_cfg,
            policy=pol,
            dry_run=False,
            task=task,
            state_resolver=state_resolver,
            actuation_spec=actuation,
            action_schema=cfg.policy.action_schema,
            action_dim=len(actuation),
        )
        if pol is not None:
            space = getattr(pol, "action_space", "joint") or "joint"
            if space == "eef" and getattr(pol, "eef_mapper", None) is not None:
                from .eef import EefStateProvider

                state_resolver.add_provider(EefStateProvider(drv, pol.eef_mapper))
            resolver = ContractResolver(
                cfg,
                drv,
                state_resolver,
                camera_manager,
                actuation_spec=actuation,
                ready=ready_actuation,
            )
            contract = getattr(pol, "embodiment_config", None)
            if not isinstance(contract, dict):
                contract = cfg.policy.embodiment_config if isinstance(cfg.policy.embodiment_config, dict) else None
            if not isinstance(contract, dict):
                contract = legacy_embodiment_config(
                    cfg.policy.observation_schema,
                    cfg.policy.action_schema,
                    len(actuation),
                    joint_count=joint_count,
                )
            result = resolver.preflight(
                pol,
                embodiment_config=contract,
                action_space=getattr(pol, "action_space", "joint") or "joint",
                action_hz=getattr(pol, "action_hz", None) or cfg.policy.action_hz,
            )
            extra_required = getattr(pol, "required_state_parts", None)
            if callable(extra_required):
                extra_required = extra_required()
            if extra_required:
                missing = state_resolver.missing_parts(list(extra_required))
                if missing:
                    result.errors.append(
                        f"driver cannot provide state part(s) {missing} required by the model"
                    )
                    result.ok = False
            for warning in result.warnings:
                _log_line("robot run", f"contract: {warning}", stdout)
            if not result.ok:
                raise PolicyCompatibilityError("; ".join(result.errors))
            controller.set_policy(pol)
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
            caps = capabilities(cfg)
            caps["actuators"] = [a.to_dict() for a in actuation]
            caps["observation_parts"] = state_resolver.available_parts()
            caps["video_roles"] = camera_manager.video_roles
            caps["camera_sources"] = camera_manager.camera_sources()
            link.capabilities = caps
        except Exception:  # noqa: BLE001
            pass
        try:
            link.acquire()
        except PlatformApiError as exc:
            raise RunnerError(
                f"cannot control device {device_id}: {exc.status_code} {exc.code}: {exc.message}"
            ) from exc

        if dry_run is False:
            try:
                state_resolver.reset_episode()
            except Exception:  # noqa: BLE001
                pass
        controller.start()
        _log_line("robot run", f"task={task!r} device={device_id} state=running", stdout)

        period = 1.0 / cfg.station.control_hz
        next_t = time.monotonic()
        started_at = next_t
        next_log = started_at + log_interval_s

        while not stop_event.is_set():
            now = time.monotonic()
            if max_s > 0 and now - started_at >= max_s:
                _log_line("robot run", "max duration reached", stdout)
                break
            _, q, dq = drv.read_actuation()
            if drv.fault_reason:
                controller.emergency_stop(f"driver fault: {drv.fault_reason}")
                _log_line("robot run", f"fault: {drv.fault_reason}", stdout)
                break

            res = controller.tick(q, dq, now=now)
            drv.tick()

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
        if "providers" in locals():
            _close_providers(providers)
        if camera_manager is not None:
            try:
                camera_manager.close()
            except Exception as exc:  # noqa: BLE001
                print(f"[robot run] camera close warning: {exc}", file=sys.stderr)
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
