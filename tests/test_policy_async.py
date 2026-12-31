from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from dream._window import Window
from dream.pacing import Pacer

from litearm_station.drivers.base import ActuatorSpec
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.policy_client import ContractSession, PolicyUnavailable
from litearm_station.settings import Settings
from litearm_station.station.controller import (
    ControlConfig,
    StationController,
    StationState,
)
from litearm_station.station.chunks import ChunkConfig, ChunkPlayer
from litearm_station.station.tasks import EmbodimentTask

READY = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
SPEC7 = tuple(ActuatorSpec(f"joint{i + 1}", "joint", -3.0, 3.0, 1.0) for i in range(7))
CONFIG = {
    "state": {"arm_q": [0, 7], "arm_dq": [7, 14]},
    "action": {"joint": [0, 7]},
    "video": {"top": "observation.images.top"},
}


def make_fake_dream(*, rtt_s=0.0, hook=None, reply_value=0.1, horizon=4):
    class DreamError(Exception):
        pass

    class DreamTimeout(DreamError):
        pass

    class DreamProtocolError(DreamError):
        pass

    state = {
        "policy_configs": [],
        "observations": [],
        "calls": 0,
        "get_action_calls": [],
        "sent": [],
        "resets": 0,
        "mode_override": None,
        "refill_override": None,
        "rtt_s": rtt_s,
    }

    class DreamClient:
        def __init__(self, *, api_key):
            self.closed = False
            self._window = None
            self._pacer = None

        def get_models(self):
            return [
                types.SimpleNamespace(
                    id="local/model",
                    servable=True,
                    embodiment="litearm",
                    embodiment_config=CONFIG,
                    cameras=["top"],
                )
            ]

        def policy(self, config):
            state["policy_configs"].append(dict(config))
            self._window = Window(int(config.get("obs_window", 9)), 1.0 / float(config.get("obs_fps", 5.0)))
            self._pacer = Pacer(
                int(config.get("execution_horizon", 30)),
                float(config.get("action_hz", 20.0)),
                float(config.get("sync_above_ms", 700.0)),
            )
            state["client"] = self

        def set_observation(self, frames, observation, *, timestamp=None):
            ts = time.monotonic() if timestamp is None else timestamp
            state["observations"].append((dict(frames), dict(observation), ts))
            self._window.add(frames, observation, ts)

        @property
        def mode(self):
            if state["mode_override"] is not None:
                return state["mode_override"]
            return self._pacer.mode

        def refill_due(self, executed, remaining):
            if state["refill_override"] is not None:
                return state["refill_override"](executed, remaining)
            return self._pacer.refill_due(executed, remaining)

        def get_action(self, commanded=None):
            state["get_action_calls"].append(commanded)
            call_no = state["calls"] + 1
            state["calls"] = call_no
            if hook is not None:
                result = hook(call_no, state)
                if isinstance(result, BaseException):
                    raise result
            state["sent"].append(self._window.build_observation())
            rtt = float(state["rtt_s"])
            if rtt > 0:
                time.sleep(rtt)
            rows = [[reply_value + call_no * 0.01 + 0.001 * j for j in range(7)] for _ in range(horizon)]
            self._pacer.record(rtt)
            return {"per_key": {"action.joint": rows}}

        def reset_episode(self):
            state["resets"] += 1
            self._window.clear()
            self._pacer.reset()

        def close(self):
            self.closed = True

    ns = types.SimpleNamespace(
        DreamError=DreamError,
        DreamTimeout=DreamTimeout,
        DreamProtocolError=DreamProtocolError,
        DreamClient=DreamClient,
    )
    return ns, state


def open_session(ns, **settings_kw):
    defaults = dict(
        api_key="lta_key",
        checkpoint="local/model",
        retries=0,
        obs_window=5,
        obs_fps=10.0,
        action_hz=20.0,
        execution_horizon=4,
        sync_above_ms=700.0,
    )
    defaults.update(settings_kw)
    settings = Settings(**defaults)
    with mock.patch.dict(sys.modules, {"dream": ns}), \
            mock.patch("litearm_station.policy_client.fetch_contract_extras", return_value={}):
        return ContractSession(
            settings,
            READY,
            actuation_spec=SPEC7,
            action_width=7,
        ).open()


def wait_until(predicate, timeout=1.5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class ObsWindowTest(unittest.TestCase):
    def test_observe_every_tick_fills_window_at_obs_fps_and_reset_clears(self) -> None:
        ns, state = make_fake_dream(rtt_s=0.0)
        counter = {"n": 0}

        class CameraManager:
            def get_frame_b64(self, role, *, now=None, max_age_s=None):
                counter["n"] += 1
                return f"frame{counter['n']}", None

        with mock.patch.dict(sys.modules, {"dream": ns}), \
                mock.patch("litearm_station.policy_client.fetch_contract_extras", return_value={}):
            policy = ContractSession(
                Settings(
                    api_key="lta_key",
                    checkpoint="local/model",
                    obs_window=20,
                    obs_fps=5.0,
                    action_hz=20.0,
                    execution_horizon=4,
                ),
                READY,
                actuation_spec=SPEC7,
                action_width=7,
                camera_manager=CameraManager(),
            ).open()
        cfg = state["policy_configs"][0]
        self.assertEqual(cfg["obs_window"], 20)
        self.assertEqual(cfg["obs_fps"], 5.0)
        obs = np.zeros(14)
        # 30 Hz ticks for one second: 30 ticks -> ~5 frames kept at 5 fps.
        for i in range(30):
            policy.observe(obs, timestamp=i / 30.0)
        self.assertEqual(len(state["observations"]), 30)
        policy(obs)
        self.assertEqual(state["calls"], 1)
        frames = state["sent"][0]["video.top"]
        self.assertGreaterEqual(len(frames), 4)
        self.assertLessEqual(len(frames), 6)
        self.assertEqual(frames[0], "frame1")
        self.assertEqual(frames, sorted(frames, key=lambda s: int(s[5:])))

        policy.reset_episode()
        self.assertEqual(state["resets"], 1)
        policy.observe(obs, timestamp=2.0)
        policy(obs)
        self.assertEqual(len(state["sent"][1]["video.top"]), 1)


class AsyncPrefetchTest(unittest.TestCase):
    def test_async_prefetch_hit_miss_offset_and_commanded(self) -> None:
        ns, state = make_fake_dream(rtt_s=0.05)
        policy = open_session(ns)
        obs = np.zeros(14)
        policy.observe(obs, timestamp=0.0, commanded=READY)
        cold = policy(obs)
        self.assertEqual(cold.shape, (4, 7))
        self.assertEqual(state["calls"], 1)
        self.assertEqual(state["policy_configs"][0]["obs_window"], 5)
        self.assertEqual(state["policy_configs"][0]["obs_fps"], 10.0)
        self.assertEqual(state["policy_configs"][0]["sync_above_ms"], 700.0)
        commanded = state["get_action_calls"][0]
        self.assertIsNotNone(commanded)
        np.testing.assert_allclose(commanded["q_r_chunk"], READY)

        # Trigger an async prefetch while the current chunk is still playing.
        new_target = READY + 0.05
        policy.observe(obs, timestamp=0.1, executed=4, remaining=2, commanded=new_target)
        self.assertTrue(wait_until(lambda: state["calls"] >= 2 and policy._prefetched is not None))
        self.assertEqual(policy._effective_mode(), "async")
        # While the reply is not consumed the call returns the prefetched chunk immediately.
        second = policy(obs)
        self.assertEqual(second.shape, (4, 7))
        self.assertEqual(policy.stats.prefetch_hits, 1)
        offset = policy.consume_install_offset()
        self.assertGreaterEqual(offset, 1)
        self.assertLessEqual(offset, 3)
        self.assertEqual(policy.stats.install_offset, offset)
        np.testing.assert_allclose(state["get_action_calls"][1]["q_r_chunk"], new_target)

    def test_prefetch_miss_raises_unavailable_without_unknown(self) -> None:
        ns, state = make_fake_dream(rtt_s=0.08)
        policy = open_session(ns)
        obs = np.zeros(14)
        policy.observe(obs, timestamp=0.0)
        policy(obs)
        policy.observe(obs, timestamp=0.1, executed=4, remaining=2)
        self.assertTrue(wait_until(lambda: state["calls"] == 2))
        # Watch the blocked/finished worker: force a fresh in-flight prefetch via hook-less slow call.
        state["refill_override"] = lambda executed, remaining: True
        policy._prefetched = None
        policy._launch_request(commanded=None, offset_eligible=True)
        with self.assertRaises(PolicyUnavailable) as caught:
            policy(obs)
        self.assertFalse(caught.exception.result_unknown)
        self.assertGreaterEqual(policy.stats.prefetch_misses, 1)
        self.assertTrue(wait_until(lambda: policy._prefetched is not None or policy._worker_error is not None))

    def test_rtt_switches_between_async_and_sync(self) -> None:
        ns, state = make_fake_dream(rtt_s=0.03)
        policy = open_session(ns, sync_above_ms=20.0)
        obs = np.zeros(14)
        policy.observe(obs, timestamp=0.0)
        policy(obs)
        self.assertEqual(state["client"].mode, "sync")
        policy.observe(obs, timestamp=0.1, executed=4, remaining=1)
        # Sync mode does not prefetch while the chunk still has rows.
        self.assertEqual(state["calls"], 1)
        self.assertFalse(policy._inflight)
        with self.assertRaises(PolicyUnavailable):
            policy(obs)
        self.assertEqual(state["calls"], 1)
        # Once the chunk is exhausted a request is launched asynchronously on the worker.
        policy._last_remaining = 0
        with self.assertRaises(PolicyUnavailable):
            policy(obs)
        self.assertTrue(wait_until(lambda: state["calls"] == 2 and not policy._inflight))
        sync_chunk = policy(obs)
        self.assertEqual(sync_chunk.shape, (4, 7))
        self.assertEqual(policy.consume_install_offset(), 0)

        # Faster RTT moves the Pacer back to async after enough samples.
        state["rtt_s"] = 0.002
        for i in range(8):
            if policy._prefetched is not None:
                policy(obs)
            else:
                policy.observe(obs, timestamp=0.25 + i * 0.01, executed=4, remaining=0)
                try:
                    policy(obs)
                except PolicyUnavailable:
                    pass
            wait_until(lambda: not policy._inflight)
            if state["client"].mode == "async" and not policy._inflight:
                break
        self.assertEqual(state["client"].mode, "async")
        while policy._prefetched is not None:
            policy(obs)
        policy.observe(obs, timestamp=0.5, executed=4, remaining=2)
        calls_before = state["calls"]
        self.assertTrue(wait_until(lambda: state["calls"] > calls_before and policy._prefetched is not None))


class AsyncSafetyTest(unittest.TestCase):
    def _controller(self, policy):
        driver = FakeArmDriver(max_joint_speed=0.8, q0=READY)
        driver.open()
        cfg = ControlConfig(
            control_hz=50.0,
            max_speed=0.5,
            chunk_hold_s=0.1,
            chunk_decelerate_s=0.2,
            chunk_timeout_s=0.4,
            policy_action_hz=10.0,
        )
        task = EmbodimentTask(7, [("arm_q", 0, 7), ("arm_dq", 7, 14)])
        ctrl = StationController(driver, READY, cfg, policy=policy, task=task)
        return driver, ctrl

    def test_timeout_result_unknown_emergency_stops(self) -> None:
        def hook(call_no, state):
            if call_no >= 2:
                return state_types["timeout"]("timeout")
            return None

        ns, state = make_fake_dream(hook=hook)
        state_types = {"timeout": ns.DreamTimeout}
        policy = open_session(ns, action_hz=10.0, execution_horizon=4, sync_above_ms=700.0)
        driver, ctrl = self._controller(policy)
        ctrl.start()
        try:
            result = None
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and ctrl.state == StationState.RUNNING:
                now = time.monotonic()
                _, pos, vel = driver.read_actuation()
                result = ctrl.tick(pos, vel, now=now)
                driver.tick()
                time.sleep(0.01)
            self.assertEqual(ctrl.state, StationState.SAFE_STOP)
            self.assertIn("result unknown", ctrl.reason)
            self.assertEqual(state["calls"], 2, "timeouts must not be retried")
            self.assertGreaterEqual(state["resets"], 1)
            if result is not None:
                self.assertTrue(result.result_unknown or "result unknown" in result.reason)
        finally:
            driver.close()
            policy.close()

    def test_estop_discards_inflight_reply(self) -> None:
        gate = threading.Event()
        started = threading.Event()

        def hook(call_no, state):
            if call_no == 2:
                started.set()
                gate.wait(timeout=2.0)
            return None

        ns, state = make_fake_dream(rtt_s=0.01, hook=hook)
        policy = open_session(ns)
        driver, ctrl = self._controller(policy)
        ctrl.start()
        try:
            now = time.monotonic()
            _, pos, vel = driver.read_actuation()
            res = ctrl.tick(pos, vel, now=now)
            self.assertTrue(res.active)
            self.assertEqual(state["calls"], 1)
            # Start a prefetch that blocks inside get_action.
            policy.observe(
                np.zeros(14),
                timestamp=now + 0.01,
                executed=4,
                remaining=2,
                commanded=READY,
            )
            self.assertTrue(started.wait(timeout=1.0))
            ctrl.emergency_stop("estop")
            self.assertEqual(ctrl.state, StationState.SAFE_STOP)
            gate.set()
            self.assertTrue(wait_until(lambda: not policy._inflight))
            self.assertIsNone(policy._prefetched)
            self.assertEqual(policy.stats.buffer_rows, 0)
            self.assertEqual(ctrl.state, StationState.SAFE_STOP)
            policy.reset_episode()
            self.assertGreaterEqual(state["resets"], 1)
        finally:
            gate.set()
            driver.close()
            policy.close()

    def test_controller_applies_install_offset(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.8, q0=READY)
        driver.open()
        rows = np.tile(np.r_[np.full(7, 0.2)], (4, 1))

        class PrefetchedPolicy:
            action_hz = 10.0
            action_space = "joint"

            def __init__(self) -> None:
                self.calls = 0
                self.offset = 2

            def __call__(self, obs):
                self.calls += 1
                return rows.copy()

            def consume_install_offset(self):
                value = self.offset
                self.offset = 0
                return value

        policy = PrefetchedPolicy()
        cfg = ControlConfig(control_hz=50.0, max_speed=0.5)
        task = EmbodimentTask(7, [("arm_q", 0, 7), ("arm_dq", 7, 14)])
        ctrl = StationController(driver, READY, cfg, policy=policy, task=task)
        ctrl.start()
        ctrl.tick(READY, np.zeros(7), now=0.0)
        self.assertEqual(ctrl.chunk_player.chunk.horizon, 2)
        self.assertEqual(ctrl.chunk_player.chunks_received, 1)
        driver.close()


class ChunkPlayerOffsetTest(unittest.TestCase):
    def test_push_start_offset_skips_rows_and_clamps(self) -> None:
        player = ChunkPlayer(ChunkConfig(), action_dim=1)
        rows = np.array([[0.0], [1.0], [2.0], [3.0]])
        player.push(rows, now=0.0, action_hz=10.0, start_offset=2)
        sample = player.sample(0.0)
        np.testing.assert_allclose(sample.action, [2.0])
        self.assertEqual(player.chunk.horizon, 2)
        player.push(rows, now=1.0, action_hz=10.0, start_offset=99)
        np.testing.assert_allclose(player.sample(1.0).action, [3.0])
        self.assertEqual(player.progress(1.05), (0, 0))
        with self.assertRaises(ValueError):
            player.push(rows, now=2.0, action_hz=10.0, start_offset=-1)


if __name__ == "__main__":
    unittest.main()
