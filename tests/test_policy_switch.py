from __future__ import annotations

import os
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np

from litearm_station.config import ArmConfig, CameraConfig, Credentials, StationConfig
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService, create_policy
from litearm_station.policy_client import PolicyFatal, PolicyUnavailable
from litearm_station.station.controller import (
    ControlConfig,
    StationController,
    StationState,
)
from litearm_station.station.live import LiveViewBridge
from litearm_station.station.policy import (
    MappedActionPolicy,
    PolicyCompatibilityError,
    PolicyRegistry,
    PolicySelection,
    default_policy_registry,
    open_policy_from_registry,
)
from litearm_station.station.safety import SafetyError

READY = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
CENTER = np.array([0.44, 0.0, 0.36])
SPAN = np.array([0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16])


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class NamedPolicy:
    def __init__(self, name: str = "p") -> None:
        self.name = name
        self.calls = 0
        self.closed = False
        self.dream_client = None
        self.stats = None

    def __call__(self, obs):
        self.calls += 1
        return np.zeros(7)

    def close(self) -> None:
        self.closed = True


class FakePlatformClient:
    def __init__(self) -> None:
        self.heartbeats: list[str | None] = []
        self.lease_session: str | None = None

    def acquire_lease(self, device_id, session_id, *, ttl_seconds=None):
        self.lease_session = session_id
        return {"device_id": device_id, "session_id": session_id}

    def heartbeat(self, device_id, *, status=None, firmware_version=None, sdk_version=None, capabilities=None):
        self.heartbeats.append(status)
        return {"id": device_id, "status": status}

    def release_lease(self, device_id, session_id):
        if self.lease_session == session_id:
            self.lease_session = None
        return {"device_id": device_id, "session_id": session_id, "released": True}


class ControllerSwitchTest(unittest.TestCase):
    def _make(self, policy=None, safe_stop="home"):
        driver = FakeArmDriver(max_joint_speed=0.75, q0=READY)
        driver.open()
        cfg = ControlConfig(
            control_hz=50.0,
            max_speed=0.75,
            action_scale=0.85,
            ema_alpha=0.3,
            span=SPAN,
            watchdog_timeout_s=0.5,
            safe_stop=safe_stop,
        )
        clock = FakeClock()
        ctrl = StationController(driver, READY, CENTER, cfg, policy=policy, clock=clock)
        return driver, ctrl, clock

    def test_switch_state_machine_stops_then_switches_then_runs(self) -> None:
        old = NamedPolicy("old")
        new = NamedPolicy("new")
        driver, ctrl, clock = self._make(policy=old)
        ctrl.start()
        ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=0.0)
        self.assertEqual(old.calls, 1)

        ctrl.prepare_switch("new model")
        self.assertEqual(ctrl.state, StationState.SWITCHING)
        self.assertIsNone(ctrl.policy)
        # Safe stop mode=home ramps back to the ready pose before switching.
        np.testing.assert_allclose(driver.state()[1], READY, atol=1e-6)

        # Switching ticks never drive the arm.
        commands_before = len(driver.commands)
        res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=0.02)
        self.assertFalse(res.active)
        self.assertEqual(len(driver.commands), commands_before)

        ctrl.complete_switch(new)
        self.assertEqual(ctrl.state, StationState.RUNNING)
        self.assertIs(ctrl.policy, new)
        res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=0.04)
        self.assertTrue(res.active)
        self.assertEqual(new.calls, 1)
        self.assertEqual(old.calls, 1)
        self.assertEqual(ctrl.summary()["switches"], 1)

    def test_switch_failure_enters_safe_stop_and_never_drives(self) -> None:
        old = NamedPolicy("old")
        driver, ctrl, clock = self._make(policy=old)
        ctrl.start()
        ctrl.prepare_switch("bad model")
        ctrl.fail_switch("model unavailable")

        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIsNone(ctrl.policy)
        self.assertIn("switch failed", ctrl.reason)
        self.assertIn("model unavailable", ctrl.reason)
        self.assertEqual(ctrl.summary()["switch_failures"], 1)

        commands_before = len(driver.commands)
        for i in range(5):
            res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=i * 0.02)
            self.assertFalse(res.active)
        self.assertEqual(len(driver.commands), commands_before)

    def test_complete_switch_without_policy_fails_safely(self) -> None:
        driver, ctrl, _ = self._make(policy=NamedPolicy("old"))
        ctrl.start()
        ctrl.prepare_switch("empty")
        with self.assertRaises(SafetyError):
            ctrl.complete_switch(None)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIsNone(ctrl.policy)

    def test_emergency_stop_during_switch_wins(self) -> None:
        driver, ctrl, clock = self._make(policy=NamedPolicy("old"))
        ctrl.start()
        ctrl.prepare_switch("new")
        ctrl.emergency_stop("estop")
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        with self.assertRaises(SafetyError):
            ctrl.complete_switch(NamedPolicy("new"))
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIsNone(ctrl.policy)
        self.assertIn("estop", ctrl.reason)

    def test_inference_timeout_after_switch_starves_into_safe_stop(self) -> None:
        def unavailable(obs):
            raise PolicyUnavailable("timeout")

        driver, ctrl, clock = self._make(policy=NamedPolicy("old"))
        ctrl.start()
        ctrl.prepare_switch("slow model")
        ctrl.complete_switch(unavailable)
        self.assertEqual(ctrl.state, StationState.RUNNING)
        for i in range(6):
            res = ctrl.tick(READY, np.zeros(7), ball_pos=CENTER, ball_vel=[0, 0, 0], now=i * 0.02)
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertIn("starvation", res.reason)
        self.assertIn("timeout", res.policy_error)


class PolicyRegistryTest(unittest.TestCase):
    def test_joint_selection_resolves_generic_adapter(self) -> None:
        registry = default_policy_registry()
        resolved = registry.resolve(
            PolicySelection(checkpoint="local/model", action_space="joint"), "litearm-pingpong"
        )
        self.assertEqual(resolved.adapter.name, "generic-joint")
        self.assertEqual(resolved.action_space, "joint")
        resolved_none = registry.resolve(
            PolicySelection(checkpoint="local/model", action_space=None), "litearm-pingpong"
        )
        self.assertEqual(resolved_none.action_space, "joint")

    def test_invalid_action_space_rejected(self) -> None:
        registry = default_policy_registry()
        with self.assertRaises(PolicyCompatibilityError) as raised:
            registry.resolve(
                PolicySelection(checkpoint="local/model", action_space="cartesian"),
                "litearm-pingpong",
            )
        self.assertIn("invalid action_space", str(raised.exception))

    def test_eef_without_explicit_mapping_is_rejected(self) -> None:
        registry = default_policy_registry()
        with self.assertRaises(PolicyCompatibilityError) as raised:
            registry.resolve(
                PolicySelection(checkpoint="local/model", action_space="eef"),
                "litearm-pingpong",
            )
        self.assertIn("eef", str(raised.exception))
        self.assertIn("refusing to guess", str(raised.exception))

    def test_joint_selection_is_embodiment_agnostic(self) -> None:
        registry = default_policy_registry()
        resolved = registry.resolve(
            PolicySelection(checkpoint="local/model", action_space="joint"), "other-robot"
        )
        self.assertEqual(resolved.adapter.name, "generic-joint")

    def test_eef_with_explicit_mapper_maps_actions(self) -> None:
        class EefPolicy:
            def __init__(self) -> None:
                self.closed = False

            def __call__(self, obs):
                return np.array([0.5, -0.5, 0.1, 0.0, 0.0, 0.0])

            def close(self) -> None:
                self.closed = True

        class EefAdapter:
            name = "fake-eef"
            embodiments = ("litearm-pingpong",)
            action_spaces = ("eef",)

            def supports_embodiment(self, embodiment: str) -> bool:
                return embodiment in self.embodiments

            def open(self, selection, **kwargs):
                return EefPolicy()

        cfg = StationConfig()
        cfg.robot.embodiment = "litearm-pingpong"
        cfg.policy.backend = "platform"
        creds = Credentials(api_key="lta_key")
        selection = PolicySelection(checkpoint="public/eef-model", action_space="eef")

        without_mapper = PolicyRegistry([EefAdapter()])
        with self.assertRaises(PolicyCompatibilityError) as raised:
            open_policy_from_registry(
                without_mapper, selection, cfg=cfg, creds=creds,
                ready=READY, ready_center=CENTER, settings=object(),
            )
        self.assertIn("explicit", str(raised.exception))

        registry = PolicyRegistry([EefAdapter()])
        seen: list[np.ndarray] = []

        def mapper(raw, obs):
            seen.append(np.asarray(raw))
            return np.full(7, 0.25)

        registry.register_eef_mapper("litearm-pingpong", mapper)
        policy = open_policy_from_registry(
            registry, selection, cfg=cfg, creds=creds,
            ready=READY, ready_center=CENTER, settings=object(),
        )
        self.assertIsInstance(policy, MappedActionPolicy)
        out = policy(np.zeros(27))
        np.testing.assert_allclose(out, np.full(7, 0.25))
        self.assertEqual(seen[0].shape, (6,))

    def test_create_policy_local_rejects_switch_and_eef(self) -> None:
        cfg = StationConfig()
        cfg.policy.backend = "local"
        cfg.policy.checkpoint = "local/configured"
        cfg.policy.npz_path = "/tmp/nonexistent.npz"
        creds = Credentials()
        with self.assertRaises(PolicyCompatibilityError):
            create_policy(
                cfg, creds, READY, CENTER,
                PolicySelection(checkpoint="local/other", action_space="joint"),
            )
        with self.assertRaises(PolicyCompatibilityError):
            create_policy(
                cfg, creds, READY, CENTER,
                PolicySelection(checkpoint="local/configured", action_space="eef"),
            )


class FakeLiveClient:
    def __init__(self) -> None:
        self.callbacks: list[tuple] = []
        self.streams_calls: list[dict] = []
        self.model: tuple | None = (None, None)
        self.prompt: str | None = None
        self.closed = False
        self.linked = True

    def get_model(self):
        return self.model

    def register_callback(self, callback, *, home=False, reset=False, prompt=False) -> None:
        self.callbacks.append((callback, home, reset, prompt))

    def stats(self) -> dict:
        return {"linked": self.linked, "streams": [], "reconnects": 0, "errors": 0, "dropped_frames": {}}

    def stream(self, obs, status, **kwargs) -> None:
        self.streams_calls.append({"obs": dict(obs), "status": status, **kwargs})

    def get_prompt(self) -> str | None:
        return self.prompt

    def close(self) -> None:
        self.closed = True


class StaticCamera:
    def open(self) -> None:
        return None

    def read_rgb(self):
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def close(self) -> None:
        return None


class ServiceSwitchTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old_home is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old_home
        self._tmp.cleanup()

    def _cfg(self) -> StationConfig:
        cfg = StationConfig()
        cfg.robot.id = "dev_1"
        cfg.robot.serial = "LA4-A-001"
        cfg.robot.embodiment = "litearm-pingpong"
        cfg.driver.mode = "fake"
        cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=READY.tolist())
        cfg.station.max_speed = 0.5
        cfg.station.heartbeat_interval_s = 0.05
        cfg.station.lease_ttl_s = 0.2
        cfg.station.heartbeat_timeout_s = 0.3
        cfg.station.bounce_span = SPAN.tolist()
        cfg.station.ready_center = CENTER.tolist()
        cfg.policy.checkpoint = "local/default-model"
        cfg.live.model = "local/default-model"
        cfg.live.model_fixed = False
        cfg.live.enabled = True
        cfg.live.fps = 50
        cfg.cameras["top"] = CameraConfig(device="", role="top", type="fake")
        return cfg

    def _service(self, factory=None, **kwargs) -> StationService:
        cfg = self._cfg()
        creds = Credentials(api_key="lta_key", api_url="http://localhost:3000")
        driver = kwargs.pop("driver", None) or FakeArmDriver(max_joint_speed=0.5, q0=READY)
        client = kwargs.pop("client", None) or FakePlatformClient()
        return StationService(
            cfg, creds, client=client, driver=driver, policy_factory=factory,
            live_enabled=kwargs.pop("live_enabled", False), **kwargs,
        )

    @staticmethod
    def _recording_factory(fail_checkpoints=("public/bad-model",)):
        created: list[NamedPolicy] = []

        def factory(*, selection=None):
            checkpoint = selection.checkpoint if selection is not None else "local/default-model"
            if checkpoint in fail_checkpoints:
                raise PolicyFatal(f"checkpoint {checkpoint!r} is not servable")
            policy = NamedPolicy(checkpoint)
            created.append(policy)
            return policy

        return factory, created

    def test_start_switch_checkpoint_and_open_new_session(self) -> None:
        factory, created = self._recording_factory()
        driver = FakeArmDriver(max_joint_speed=0.5, q0=READY)
        svc = self._service(factory=factory, driver=driver)
        svc.start()
        try:
            res = svc.command("start")
            self.assertTrue(res["ok"], res)
            self.assertEqual(svc.snapshot()["station"]["state"], "running")
            self.assertEqual(len(created), 1)
            first = created[0]
            self.assertEqual(first.name, "local/default-model")

            res = svc.command(
                "start",
                selection=PolicySelection(checkpoint="public/model-b", action_space="joint"),
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(first.closed)
            self.assertEqual(len(created), 2)
            second = created[1]
            self.assertEqual(second.name, "public/model-b")
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "running")
            self.assertEqual(snap["policy"]["checkpoint"], "public/model-b")
            self.assertEqual(snap["policy"]["action_space"], "joint")
            self.assertEqual(svc.controller.summary()["switches"], 1)

            first_calls = first.calls
            before = second.calls
            time.sleep(0.12)
            self.assertGreater(second.calls, before)
            self.assertEqual(first.calls, first_calls)  # old policy is never called again

            # Switching while running to another checkpoint replaces the session again.
            res = svc.command(
                "start",
                selection=PolicySelection(checkpoint="public/model-c", action_space="joint"),
            )
            self.assertTrue(res["ok"], res)
            self.assertTrue(second.closed)
            self.assertEqual(len(created), 3)
            self.assertEqual(svc.snapshot()["policy"]["checkpoint"], "public/model-c")

            # Requesting the currently running model is an idempotent no-op.
            res = svc.command(
                "start",
                selection=PolicySelection(checkpoint="public/model-c", action_space="joint"),
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(len(created), 3)
        finally:
            svc.shutdown()

    def test_failed_switch_enters_safe_stop_and_reports_error(self) -> None:
        factory, created = self._recording_factory()
        driver = FakeArmDriver(max_joint_speed=0.5, q0=READY)
        svc = self._service(factory=factory, driver=driver)
        svc.start()
        try:
            self.assertTrue(svc.command("start")["ok"])
            time.sleep(0.05)
            res = svc.command(
                "start",
                selection=PolicySelection(checkpoint="public/bad-model", action_space="joint"),
            )
            self.assertFalse(res["ok"])
            self.assertIn("switch failed", res["message"])
            self.assertIn("not servable", res["message"])
            self.assertEqual(svc.snapshot()["station"]["state"], "safe_stop")
            self.assertIn("switch failed", svc.snapshot()["station"]["reason"])
            self.assertTrue(created[0].closed)
            self.assertIsNone(svc.controller.policy)
            self.assertIsNone(svc.policy)

            commands_before = len(driver.commands)
            time.sleep(0.1)
            self.assertEqual(len(driver.commands), commands_before)
        finally:
            svc.shutdown()

    def test_invalid_action_space_rejected_before_motion(self) -> None:
        factory, created = self._recording_factory()
        svc = self._service(factory=factory)
        svc.start()
        try:
            res = svc.command(
                "start",
                selection=PolicySelection(checkpoint="public/model-b", action_space="cartesian"),
            )
            self.assertFalse(res["ok"])
            self.assertIn("action_space", res["message"])
            self.assertEqual(created, [])
            self.assertEqual(svc.snapshot()["station"]["state"], "idle")

            res = svc.command(
                "start",
                selection=PolicySelection(checkpoint=None, action_space="joint"),
            )
            self.assertFalse(res["ok"])
            self.assertIn("requires a checkpoint", res["message"])
        finally:
            svc.shutdown()

    def test_eef_selection_rejected_without_explicit_mapper(self) -> None:
        svc = self._service(factory=None)  # default create_policy path
        svc.start()
        try:
            res = svc.command(
                "start",
                selection=PolicySelection(checkpoint="public/eef-model", action_space="eef"),
            )
            self.assertFalse(res["ok"])
            self.assertIn("eef", res["message"])
            self.assertIn("refusing to guess", res["message"])
            self.assertEqual(svc.snapshot()["station"]["state"], "safe_stop")
            self.assertIsNone(svc.policy)
        finally:
            svc.shutdown()

    def test_selection_with_non_start_action_is_rejected(self) -> None:
        factory, _ = self._recording_factory()
        svc = self._service(factory=factory)
        svc.start()
        try:
            res = svc.command(
                "stop",
                selection=PolicySelection(checkpoint="public/model-b", action_space="joint"),
            )
            self.assertFalse(res["ok"])
            self.assertIn("only valid with start", res["message"])
        finally:
            svc.shutdown()

    def test_live_bridge_switches_two_checkpoints_end_to_end(self) -> None:
        factory, created = self._recording_factory()
        svc = self._service(factory=factory)
        svc.start()
        client = FakeLiveClient()
        bridge = LiveViewBridge(
            svc.cfg,
            svc.creds,
            driver=svc.driver,
            command_handler=svc.command,
            client_factory=lambda *a, **k: client,
            cameras={"top": StaticCamera()},
        )
        bridge.start()
        try:
            deadline = time.monotonic() + 2.0
            while not client.callbacks and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(client.callbacks)
            callback = client.callbacks[0][0]

            client.model = ("public/model-a", "joint")
            result = callback(SimpleNamespace(value="start"))
            self.assertEqual(result, {"state": "running"})
            self.assertEqual(svc.snapshot()["policy"]["checkpoint"], "public/model-a")

            client.model = ("public/model-b", "joint")
            result = callback(SimpleNamespace(value="start"))
            self.assertEqual(result, {"state": "running"})
            self.assertEqual(svc.snapshot()["policy"]["checkpoint"], "public/model-b")
            self.assertTrue(created[0].closed)
            self.assertFalse(created[1].closed)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not any(
                call["model"] == ("public/model-b", "joint") for call in client.streams_calls
            ):
                time.sleep(0.01)
            self.assertTrue(
                any(call["model"] == ("public/model-b", "joint") for call in client.streams_calls)
            )

            client.model = ("public/bad-model", "joint")
            result = callback(SimpleNamespace(value="start"))
            self.assertIn("error", result)
            self.assertIn("switch failed", result["error"])
            self.assertEqual(svc.snapshot()["station"]["state"], "safe_stop")
        finally:
            bridge.close()
            svc.shutdown()


if __name__ == "__main__":
    unittest.main()
