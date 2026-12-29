"""Driver certification test suite (B14).

Runs the repeatable checks required before a driver vendor can be marked certified:

* ``dry_run``    - read-only driver reads state and refuses all motion commands
* ``limits``     - out-of-limit commands are rejected and the control loop clamps targets
* ``estop``      - emergency stop enters the safe state and stops driving
* ``disconnect`` - platform link loss triggers a safe stop
* ``watchdog``   - missed control ticks trigger a safe stop
* ``long_run``   - sustained closed-loop operation stays finite and inside limits

Usage::

    python -m litearm_station.certification --config ~/.litearm/station.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import (
    StationConfig,
    load_station_config,
)
from .drivers import create_driver
from .drivers.base import DriverError
from .station.controller import ControlConfig, StationController, StationState
from .station.link import LinkConfig, PlatformLink
from .station.safety import SafetyError
from .station.tasks import GenericTask

READY = np.array([0.0, -0.5, 0.8, -0.3, 0.0, 0.2])
CENTER = np.array([0.0, 0.0, 0.0])


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class ZeroChunkPolicy:
    action_hz = 20.0

    def __init__(self, joint_count: int = 6, horizon: int = 4) -> None:
        self.joint_count = joint_count
        self.horizon = horizon
        self.calls = 0
        self.closed = False

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.zeros((self.horizon, self.joint_count), dtype=np.float32)

    def close(self) -> None:
        self.closed = True


class _UnstableClient:
    """Fake platform transport whose heartbeat always fails (disconnect check)."""

    def __init__(self) -> None:
        self.fail = False

    def acquire_lease(self, device_id, session_id, *, ttl_seconds=None):
        return {"device_id": device_id, "session_id": session_id}

    def heartbeat(self, device_id, **kwargs):
        if self.fail:
            from .platform_client import PlatformUnavailable

            raise PlatformUnavailable("heartbeat failed")
        return {"id": device_id}


def _ready_of(cfg: StationConfig, driver: Any) -> np.ndarray:
    _, arm = cfg.primary_arm()
    ready = np.asarray(arm.home, dtype=np.float64).reshape(-1)
    if hasattr(driver, "describe"):
        desc = driver.describe()
        if desc.joint_count != ready.size:
            ready = np.asarray(desc.home if desc.home is not None else READY[: desc.joint_count])
    return ready


def _control_cfg(cfg: StationConfig, ready: np.ndarray) -> ControlConfig:
    span = np.full(ready.size, 0.25, dtype=np.float64)
    if cfg.station.bounce_span and len(cfg.station.bounce_span) == ready.size:
        span = np.asarray(cfg.station.bounce_span, dtype=np.float64)
    return ControlConfig(
        control_hz=cfg.station.control_hz,
        max_speed=cfg.station.max_speed,
        action_scale=cfg.station.action_scale,
        ema_alpha=cfg.station.ema_alpha,
        span=span,
        watchdog_timeout_s=cfg.station.watchdog_timeout_s,
        safe_stop="off" if cfg.station.safe_stop == "off" else "home",
        home_speed=cfg.station.home_speed if hasattr(cfg.station, "home_speed") else 0.35,
    )


def _controller(cfg: StationConfig, driver: Any, policy: Any, clock: FakeClock) -> StationController:
    ready = _ready_of(cfg, driver)
    desc = driver.describe() if hasattr(driver, "describe") else None
    if not hasattr(desc, "joint_count"):
        desc = _generic(ready)
    task = GenericTask(desc)
    return StationController(
        driver,
        ready,
        CENTER,
        _control_cfg(cfg, ready),
        policy=policy,
        clock=clock,
        task=task,
    )


def _generic(ready: np.ndarray):
    from .embodiment import EmbodimentDescription, JointSpec

    return EmbodimentDescription(
        id="certification",
        joints=tuple(JointSpec(f"j{i}", -np.pi, np.pi) for i in range(ready.size)),
    )


def certify_driver(
    cfg: StationConfig,
    *,
    plugin: str | None = None,
    long_run_steps: int = 2000,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Runs the certification checks and returns a JSON-serializable report."""
    raw_clock = clock or FakeClock()
    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn()
            checks[name] = {"ok": True, "detail": detail}
        except Exception as exc:  # noqa: BLE001 - report every check failure
            checks[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}

    # 1. dry-run / read-only
    def check_dry_run() -> str:
        drv = create_driver(cfg, read_only=True, plugin=plugin)
        drv.open()
        try:
            _, q, dq = drv.state()
            arr = np.asarray(q, dtype=float).reshape(-1)
            assert arr.size >= 1 and np.isfinite(arr).all() and np.isfinite(dq).all()
            try:
                drv.command(arr)
            except DriverError:
                return f"read state ({arr.size} joints); command refused in read-only mode"
            raise AssertionError("read-only driver accepted a motion command")
        finally:
            drv.close()

    # 2. joint limits
    def check_limits() -> str:
        drv = create_driver(cfg, read_only=False, plugin=plugin)
        drv.open()
        try:
            ready = _ready_of(cfg, drv)
            desc = drv.describe()
            upper = np.asarray(desc.joint_upper, dtype=float)
            lower = np.asarray(desc.joint_lower, dtype=float)
            outside = upper + 1.0
            rejected = False
            try:
                drv.command(outside)
            except DriverError:
                rejected = True
            assert rejected, "driver accepted a target outside its declared joint limits"
            clk = FakeClock()
            policy = ZeroChunkPolicy(joint_count=ready.size)
            policy.__call__ = lambda obs: np.full((1, ready.size), 10.0, dtype=np.float32)  # type: ignore[method-assign]
            ctrl = _controller(cfg, drv, policy, clk)
            ctrl.start()
            for i in range(20):
                clk.t += 0.02
                ctrl.tick(ready, np.zeros(ready.size), now=clk.t)
                assert np.all(ctrl.target >= lower - 1e-9) and np.all(ctrl.target <= upper + 1e-9)
                assert np.all(np.abs(ctrl.target - ready) <= 0.25 + 1e-6)
            ctrl.stop()
            return "out-of-limit command rejected; controller targets clamped to safe window"
        finally:
            drv.close()

    # 3. emergency stop
    def check_estop() -> str:
        drv = create_driver(cfg, read_only=False, plugin=plugin)
        drv.open()
        try:
            clock_ = FakeClock()
            ctrl = _controller(cfg, drv, ZeroChunkPolicy(joint_count=_ready_of(cfg, drv).size), clock_)
            ctrl.start()
            ctrl.emergency_stop("estop")
            assert ctrl.state == StationState.SAFE_STOP
            made_before = len(getattr(drv, "commands", []))
            for i in range(3):
                clock_.t += 0.02
                res = ctrl.tick(_ready_of(cfg, drv), np.zeros(_ready_of(cfg, drv).size), now=clock_.t)
                assert not res.active
            assert len(getattr(drv, "commands", [])) == made_before
            if hasattr(drv, "torque_is_off") and cfg.station.safe_stop == "off":
                assert drv.torque_is_off
            return "emergency stop enters safe stop and stops issuing commands"
        finally:
            drv.close()

    # 4. platform disconnect
    def check_disconnect() -> str:
        drv = create_driver(cfg, read_only=False, plugin=plugin)
        drv.open()
        try:
            clock_ = FakeClock()
            ctrl = _controller(cfg, drv, ZeroChunkPolicy(joint_count=_ready_of(cfg, drv).size), clock_)
            transport = _UnstableClient()
            link = PlatformLink(
                transport,
                cfg.robot.id or "cert-device",
                "cert-session",
                LinkConfig(
                    heartbeat_interval_s=0.1,
                    lease_ttl_s=0.3,
                    heartbeat_timeout_s=0.1,
                    reconnect_min_s=0.1,
                    reconnect_max_s=0.2,
                ),
                clock=clock_,
                on_disconnect=lambda reason: ctrl.emergency_stop(f"platform disconnect: {reason}"),
            )
            link.acquire()
            ctrl.start()
            transport.fail = True
            clock_.t += 0.2
            link.tick_once(clock_.t)
            assert ctrl.state == StationState.SAFE_STOP
            assert "disconnect" in ctrl.reason
            return "heartbeat failure triggers controller safe stop"
        finally:
            drv.close()

    # 5. watchdog
    def check_watchdog() -> str:
        drv = create_driver(cfg, read_only=False, plugin=plugin)
        drv.open()
        try:
            clock_ = FakeClock()
            ready = _ready_of(cfg, drv)
            ctrl = _controller(cfg, drv, ZeroChunkPolicy(joint_count=ready.size), clock_)
            ctrl.start()
            clock_.t = 0.0
            res = ctrl.tick(ready, np.zeros(ready.size), now=0.0)
            assert res.active
            clock_.t = ctrl.cfg.watchdog_timeout_s + 0.05
            res = ctrl.tick(ready, np.zeros(ready.size), now=clock_.t)
            assert ctrl.state == StationState.SAFE_STOP
            assert "watchdog" in res.reason
            return "missed control ticks trigger watchdog safe stop"
        finally:
            drv.close()

    # 6. long run
    def check_long_run() -> str:
        drv = create_driver(cfg, read_only=False, plugin=plugin)
        drv.open()
        try:
            clock_ = FakeClock()
            ready = _ready_of(cfg, drv)
            policy = ZeroChunkPolicy(joint_count=ready.size, horizon=4)
            ctrl = _controller(cfg, drv, policy, clock_)
            desc = drv.describe()
            lower = np.asarray(desc.joint_lower, dtype=float)
            upper = np.asarray(desc.joint_upper, dtype=float)
            ctrl.start()
            active = 0
            for i in range(int(long_run_steps)):
                clock_.t += 0.02
                _, q, dq = drv.state()
                res = ctrl.tick(np.asarray(q), np.asarray(dq), now=clock_.t)
                drv.tick()
                if res.active:
                    active += 1
                assert ctrl.state in (StationState.RUNNING, StationState.IDLE)
                assert np.isfinite(ctrl.target).all()
                assert np.all(ctrl.target >= lower - 1e-9) and np.all(ctrl.target <= upper + 1e-9)
            ctrl.stop()
            assert active > long_run_steps // 2
            return (
                f"{long_run_steps} ticks active={active} policy_calls={policy.calls} "
                f"chunks={ctrl.summary()['chunks']}"
            )
        finally:
            drv.close()

    record("dry_run", check_dry_run)
    record("limits", check_limits)
    record("estop", check_estop)
    record("disconnect", check_disconnect)
    record("watchdog", check_watchdog)
    record("long_run", check_long_run)

    return {
        "plugin": plugin or cfg.driver.plugin or cfg.driver.mode,
        "embodiment": cfg.robot.embodiment,
        "passed": all(item["ok"] for item in checks.values()),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the driver certification suite")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--plugin", default=None)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args(argv)
    cfg = load_station_config(args.config)
    report = certify_driver(cfg, plugin=args.plugin, long_run_steps=args.steps)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
