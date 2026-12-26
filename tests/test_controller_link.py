from __future__ import annotations

import unittest

import numpy as np

from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.platform_client import PlatformApiError, PlatformUnavailable
from litearm_station.policy_client import PolicyFatal, PolicyUnavailable
from litearm_station.station.controller import ControlConfig, StationController, StationState
from litearm_station.station.link import LinkConfig, PlatformLink
from litearm_station.station.safety import EmaJointTargets, build_joint_limits


READY = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
CENTER = np.array([0.44, 0.0, 0.36])
SPAN = np.array([0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16])


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class ZeroPolicy:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        return np.zeros(7)


class FakePlatformClient:
    def __init__(self) -> None:
        self.heartbeats: list[str | None] = []
        self.lease_session: str | None = None
        self.released: list[str] = []
        self.fail_heartbeat: Exception | None = None
        self.fail_lease: Exception | None = None

    def acquire_lease(self, device_id, session_id, *, ttl_seconds=None):
        if self.fail_lease is not None:
            raise self.fail_lease
        if self.lease_session and self.lease_session != session_id:
            raise PlatformApiError(409, "conflict", "Device is controlled by another session")
        self.lease_session = session_id
        return {"device_id": device_id, "session_id": session_id}

    def heartbeat(self, device_id, *, status=None, firmware_version=None, sdk_version=None, capabilities=None):
        if self.fail_heartbeat is not None:
            raise self.fail_heartbeat
        self.heartbeats.append(status)
        return {"id": device_id, "status": status}

    def release_lease(self, device_id, session_id):
        self.released.append(session_id)
        if self.lease_session == session_id:
            self.lease_session = None
        return {"device_id": device_id, "session_id": session_id, "released": True}


class ControllerTest(unittest.TestCase):
    def _make(self, policy=None, safe_stop="home", dry_run=False, clock=None, max_speed=0.75):
        driver = FakeArmDriver(max_joint_speed=max_speed, q0=READY)
        driver.open()
        cfg = ControlConfig(
            control_hz=50.0,
            max_speed=max_speed,
            action_scale=0.85,
            ema_alpha=0.3,
            span=SPAN,
            watchdog_timeout_s=0.5,
            safe_stop=safe_stop,
        )
        clock = clock or FakeClock()
        ctrl = StationController(driver, READY, CENTER, cfg, policy=policy, clock=clock, dry_run=dry_run)
        return driver, ctrl, clock

    def test_ema_and_limits(self) -> None:
        ema = EmaJointTargets(build_joint_limits(READY, SPAN), 0.3)
        ema.reset(READY)
        out = ema(np.ones(7))
        self.assertTrue(np.all(out <= READY + SPAN + 1e-9))
        self.assertTrue(np.all(out >= READY - SPAN - 1e-9))
        with self.assertRaises(Exception):
            ema(np.full(7, np.nan))

    def test_tick_clamps_slew_and_policy_called(self) -> None:
        policy = ZeroPolicy()
        driver, ctrl, clock = self._make(policy=policy, max_speed=0.5)
        ctrl.start()
        res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER + [0, 0, 0.2], ball_vel=[0, 0, -0.1], now=0.0)
        self.assertTrue(res.active)
        self.assertEqual(policy.calls, 1)
        delta = np.max(np.abs(res.target - READY))
        self.assertLessEqual(delta, 0.5 * 0.02 + 1e-9)
        # Repeated steps stay inside the safe window.
        t = 0.0
        for _ in range(200):
            t += 0.02
            res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER + [0, 0, 0.2], ball_vel=[0, 0, -0.1], now=t)
        self.assertTrue(np.all(res.target <= READY + SPAN + 1e-9))
        self.assertTrue(np.all(res.target >= READY - SPAN - 1e-9))

    def test_watchdog_triggers_safe_stop(self) -> None:
        driver, ctrl, clock = self._make(policy=ZeroPolicy())
        ctrl.start()
        ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=0.0)
        res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=1.0)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("watchdog", res.reason)
        # safe_stop=home ramped to ready
        self.assertTrue(np.allclose(driver.state()[1], READY, atol=1e-6))

    def test_policy_fatal_stops_and_off_mode_torques_off(self) -> None:
        def bad_policy(obs):
            raise PolicyFatal("bad reply")

        driver, ctrl, _ = self._make(policy=bad_policy, safe_stop="off")
        ctrl.start()
        res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=0.0)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("policy fatal", res.reason)
        self.assertTrue(driver.torque_is_off)
        # Later idle ticks must not re-enable torque or send ready targets.
        commands_before = len(driver.commands)
        ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=0.02)
        self.assertEqual(len(driver.commands), commands_before)

    def test_policy_unavailable_starves_then_stops(self) -> None:
        def unavailable(obs):
            raise PolicyUnavailable("timeout")

        driver, ctrl, _ = self._make(policy=unavailable)
        ctrl.start()
        for i in range(5):
            res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=i * 0.02)
            self.assertEqual(ctrl.state, StationState.RUNNING)
        res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=5 * 0.02)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("starvation", res.reason)

    def test_dry_run_never_commands(self) -> None:
        driver, ctrl, _ = self._make(policy=ZeroPolicy(), dry_run=True)
        for i in range(5):
            res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=i * 0.02)
            self.assertFalse(res.active)
        self.assertEqual(driver.commands, [])
        with self.assertRaises(Exception):
            ctrl.start()


class LinkTest(unittest.TestCase):
    def _link(self, client, clock, **kwargs):
        events = {"disconnect": [], "reconnect": []}
        link = PlatformLink(
            client,
            "dev_1",
            "session-1",
            LinkConfig(heartbeat_interval_s=1.0, lease_ttl_s=4.0, heartbeat_timeout_s=2.5),
            clock=clock,
            on_disconnect=lambda reason: events["disconnect"].append(reason),
            on_reconnect=lambda: events["reconnect"].append(True),
            **kwargs,
        )
        return link, events

    def test_heartbeat_interval_and_close(self) -> None:
        client = FakePlatformClient()
        clock = FakeClock(0.0)
        link, _ = self._link(client, clock)
        link.acquire()
        self.assertTrue(link.connected)
        self.assertEqual(client.heartbeats, ["ONLINE"])
        self.assertEqual(link.tick_once(0.5)["action"], "skip")
        self.assertEqual(link.tick_once(1.0)["action"], "heartbeat")
        self.assertEqual(link.tick_once(1.5)["action"], "skip")
        result = link.close("OFFLINE")
        self.assertTrue(result["heartbeat"])
        self.assertTrue(result["released"])
        self.assertEqual(client.heartbeats[-1], "OFFLINE")

    def test_timeout_triggers_disconnect_once_then_reconnect(self) -> None:
        client = FakePlatformClient()
        clock = FakeClock(0.0)
        link, events = self._link(client, clock)
        link.acquire()
        client.fail_heartbeat = PlatformUnavailable("network down")
        self.assertEqual(link.tick_once(1.0)["action"], "error")
        self.assertTrue(link.connected)
        self.assertEqual(link.tick_once(2.0)["action"], "error")
        self.assertTrue(link.connected)
        self.assertEqual(link.tick_once(3.0)["action"], "error")
        self.assertFalse(link.connected)
        self.assertEqual(len(events["disconnect"]), 1)
        self.assertIn("timeout", events["disconnect"][0])
        # A reconnect attempt while the network is still down does not notify again.
        self.assertEqual(link.tick_once(3.5)["action"], "error")
        self.assertEqual(len(events["disconnect"]), 1)
        self.assertEqual(link.tick_once(4.0)["action"], "wait_reconnect")

        client.fail_heartbeat = None
        res = link.tick_once(5.0)
        self.assertEqual(res["action"], "reconnected")
        self.assertTrue(link.connected)
        self.assertEqual(events["reconnect"], [True])

    def test_fatal_auth_error_stops_reconnecting(self) -> None:
        client = FakePlatformClient()
        clock = FakeClock(0.0)
        link, events = self._link(client, clock)
        link.acquire()
        client.fail_heartbeat = PlatformApiError(401, "invalid_api_key", "revoked")
        res = link.tick_once(1.0)
        self.assertEqual(res["action"], "fatal")
        self.assertFalse(link.connected)
        self.assertEqual(len(events["disconnect"]), 1)
        self.assertEqual(link.tick_once(5.0)["action"], "fatal")

    def test_lease_conflict_on_acquire(self) -> None:
        client = FakePlatformClient()
        client.lease_session = "other-session"
        clock = FakeClock(0.0)
        link, _ = self._link(client, clock)
        with self.assertRaises(PlatformApiError) as raised:
            link.acquire()
        self.assertEqual(raised.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
