from __future__ import annotations

import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from litearm_station.config import ArmConfig, Credentials, StationConfig
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.station.controller import ControlConfig, StationController, StationState
from litearm_station.station.kinematics import PoseIKError, PoseIKResult, PoseIKSolver

READY = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
HAS_LITEARM = importlib.util.find_spec("litearm") is not None
HAS_PINOCCHIO = HAS_LITEARM and importlib.util.find_spec("pinocchio") is not None
HAS_DRIVER_PLUGIN = importlib.util.find_spec("litearm_driver_litearm") is not None


def make_controller(driver=None, *, ready=None, **cfg_kw):
    driver = driver or FakeArmDriver(max_joint_speed=0.5, q0=READY)
    driver.open()
    ready_arr = READY if ready is None else np.asarray(ready, dtype=float)
    cfg_kw.setdefault("control_hz", 50.0)
    cfg_kw.setdefault("max_speed", 0.5)
    cfg_kw.setdefault("home_speed", 0.35)
    cfg_kw.setdefault("safe_stop", "home")
    return StationController(driver, ready_arr, ControlConfig(**cfg_kw)), driver


class ControllerMoveJointTest(unittest.TestCase):
    def test_idle_tick_holds_ready_by_default(self) -> None:
        controller, driver = make_controller()
        np.testing.assert_allclose(controller.hold_target, READY)
        res = controller.tick(READY, np.zeros(7), now=1.0)
        self.assertEqual(res.state, "idle")
        np.testing.assert_allclose(controller.target, READY)
        np.testing.assert_allclose(driver.state()[1], READY)

    def test_move_joint_list_executes_and_idle_holds_new_target(self) -> None:
        controller, driver = make_controller()
        target = [0.2, -0.1, 0.3, -0.2, 0.1, 0.0, 0.05]
        res = controller.move_joint(target)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["action"], "move_joint")
        self.assertEqual(res["reason"], "move_joint")
        self.assertEqual(res["state"], "idle")
        np.testing.assert_allclose(res["target"], target)
        self.assertAlmostEqual(res["speed"], 0.35)
        np.testing.assert_allclose(controller.hold_target, target)
        np.testing.assert_allclose(controller.target, target)
        self.assertEqual(controller.state, StationState.IDLE)
        self.assertEqual(controller.reason, "move_joint")
        np.testing.assert_allclose(driver.state()[1], target, atol=1e-6)
        # IDLE tick must keep holding the move target, not snap back to ready/home.
        controller.tick(driver.state()[1], np.zeros(7), now=1.0)
        np.testing.assert_allclose(controller.target, target)
        np.testing.assert_allclose(controller.hold_target, target)
        np.testing.assert_allclose(controller._filtered_target, target)

    def test_move_joint_mapping_partial_keeps_other_joints_and_gripper(self) -> None:
        ready8 = np.concatenate((READY, [0.3]))
        driver = FakeArmDriver(max_joint_speed=0.5, q0=READY, gripper_range=(0.0, 1.0), gripper=0.3)
        controller, driver = make_controller(driver, ready=ready8)
        res = controller.move_joint({"joint1": 0.25, "joint4": -0.15})
        self.assertTrue(res["ok"], res)
        expected_full = ready8.copy()
        expected_full[0] = 0.25
        expected_full[3] = -0.15
        np.testing.assert_allclose(controller.hold_target, expected_full)
        np.testing.assert_allclose(res["target"], [0.25, -0.2, 0.3, -0.15, 0.2, -0.1, 0.0])
        self.assertAlmostEqual(driver._gripper_target, 0.3)
        self.assertAlmostEqual(driver._gripper, 0.3)

    def test_move_joint_validation_errors_do_not_move(self) -> None:
        controller, driver = make_controller()
        before = len(driver.commands)
        cases = [
            ({"joints": [0.0] * 6}, "invalid_target"),
            ({"joints": {"nope": 0.1}}, "invalid_target"),
            ({"joints": {"joint1": float("nan")}}, "invalid_target"),
            ({"joints": {"joint1": float("inf")}}, "invalid_target"),
            ({"joints": {"joint1": "abc"}}, "invalid_target"),
            ({"joints": {"joint1": True}}, "invalid_target"),
            ({"joints": [0.0] * 7, "speed": 0.0}, "invalid_speed"),
            ({"joints": [0.0] * 7, "speed": -0.1}, "invalid_speed"),
            ({"joints": [0.0] * 7, "speed": 10.0}, "invalid_speed"),
            ({"joints": [0.0] * 7, "speed": "fast"}, "invalid_speed"),
        ]
        for kwargs, reason in cases:
            res = controller.move_joint(**kwargs)
            self.assertFalse(res["ok"], kwargs)
            self.assertEqual(res["reason"], reason, kwargs)
            self.assertEqual(res["state"], "idle")
        # Out-of-limits returns the actual limits and never clips silently.
        res = controller.move_joint({"joint1": 4.0})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "out_of_limits")
        self.assertIn("3.141593", res["message"])
        self.assertEqual(len(driver.commands), before)
        np.testing.assert_allclose(controller.hold_target, READY)
        self.assertNotEqual(controller.reason, "move_joint")

    def test_move_joint_speed_cap_and_default(self) -> None:
        controller, _driver = make_controller(max_speed=0.5, home_speed=0.35)
        res = controller.move_joint({"joint1": 0.1}, speed=0.5)
        self.assertTrue(res["ok"], res)
        self.assertAlmostEqual(res["speed"], 0.5)
        # Actuator max_velocity (0.4) is stricter than cfg.max_speed (0.5).
        driver = FakeArmDriver(max_joint_speed=0.4, q0=READY)
        controller, _ = make_controller(driver, max_speed=0.5, home_speed=0.35)
        res = controller.move_joint({"joint1": 0.1}, speed=0.45)
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "invalid_speed")
        self.assertIn("0.400", res["message"])
        res = controller.move_joint({"joint1": 0.1})
        self.assertTrue(res["ok"], res)
        self.assertAlmostEqual(res["speed"], 0.35)

    def test_move_joint_state_gating(self) -> None:
        # RUNNING rejects point-to-point motion.
        controller, _driver = make_controller()
        controller.policy = lambda obs: np.zeros(7)
        controller.start()
        res = controller.move_joint({"joint1": 0.1})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "state_not_ready")
        self.assertEqual(controller.state, StationState.RUNNING)
        # ERROR requires reset.
        controller.state = StationState.ERROR
        res = controller.move_joint({"joint1": 0.1})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "state_not_ready")
        # SAFE_STOP is allowed and ends in IDLE.
        controller, _driver = make_controller()
        controller.state = StationState.SAFE_STOP
        res = controller.move_joint({"joint1": 0.1})
        self.assertTrue(res["ok"], res)
        self.assertEqual(controller.state, StationState.IDLE)
        self.assertEqual(controller.reason, "move_joint")
        # dry_run rejects.
        dry_driver = FakeArmDriver(read_only=True, q0=READY)
        dry = StationController(dry_driver, READY, ControlConfig(), dry_run=True)
        res = dry.move_joint({"joint1": 0.1})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "dry_run")

    def test_home_and_reset_restore_hold_target_ready(self) -> None:
        controller, driver = make_controller()
        self.assertTrue(controller.move_joint({"joint1": 0.25})["ok"])
        self.assertAlmostEqual(controller.hold_target[0], 0.25)
        controller.home()
        np.testing.assert_allclose(controller.hold_target, READY)
        np.testing.assert_allclose(controller.target, READY)
        self.assertEqual(controller.reason, "home")
        self.assertEqual(controller.state, StationState.IDLE)
        self.assertTrue(controller.move_joint({"joint1": 0.25})["ok"])
        controller.reset()
        np.testing.assert_allclose(controller.hold_target, READY)
        np.testing.assert_allclose(controller.target, READY)
        self.assertEqual(controller.reason, "reset")
        # reset() keeps its existing semantics: it does not command the driver.
        controller.tick(driver.state()[1], np.zeros(7), now=1.0)
        np.testing.assert_allclose(controller.target, READY)

    def test_safe_stop_modes_sync_hold_target(self) -> None:
        controller, driver = make_controller(safe_stop="home")
        self.assertTrue(controller.move_joint({"joint1": 0.25})["ok"])
        controller.emergency_stop("estop")
        self.assertEqual(controller.state, StationState.SAFE_STOP)
        np.testing.assert_allclose(controller.hold_target, READY)
        np.testing.assert_allclose(driver.state()[1], READY, atol=1e-6)

        hold_controller, hold_driver = make_controller(safe_stop="hold")
        self.assertTrue(hold_controller.move_joint({"joint1": 0.25})["ok"])
        measured = hold_driver.state()[1].copy()
        hold_controller.stop("remote stop")
        self.assertEqual(hold_controller.state, StationState.SAFE_STOP)
        np.testing.assert_allclose(hold_controller.hold_target, measured)

    def test_estop_during_move_interrupts_and_keeps_safe_state(self) -> None:
        class EstopDuringRampDriver(FakeArmDriver):
            def __init__(self) -> None:
                super().__init__(max_joint_speed=0.5, q0=READY)
                self.controller: StationController | None = None

            def ramp_to_actuation(self, target, max_vel=0.35, settle_s=0.3) -> None:
                # Simulate an emergency stop arriving while the ramp is executing.
                if self.controller is not None:
                    self.controller.emergency_stop("estop")
                super().ramp_to_actuation(target, max_vel=max_vel, settle_s=settle_s)

        driver = EstopDuringRampDriver()
        controller, driver = make_controller(driver)
        driver.controller = controller
        res = controller.move_joint({"joint1": 0.25})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "estop_interrupted")
        self.assertEqual(controller.state, StationState.SAFE_STOP)
        self.assertIn("estop", controller.reason)
        np.testing.assert_allclose(controller.hold_target, READY)
        np.testing.assert_allclose(controller.target, READY)


class MockPoseSolver:
    frames = ("tool", "flange")
    default_frame = "tool"

    def __init__(self, *, q=None, fail: Exception | None = None, fk_pose=None) -> None:
        self.q = q if q is not None else [0.2, -0.1, 0.3, -0.2, 0.1, 0.0, 0.0]
        self.fail = fail
        self.fk_pose = fk_pose or [0.0, 0.0, 0.5, 0.0, 0.0, 1.57]
        self.solve_calls: list[tuple[Any, Any, Any]] = []
        self.fk_calls: list[tuple[Any, Any]] = []

    def available(self) -> tuple[bool, str]:
        return True, ""

    def fk(self, q, frame=None):
        self.fk_calls.append((list(q), frame))
        return tuple(self.fk_pose)

    def solve(self, pose, q_seed, frame=None):
        self.solve_calls.append((list(pose), list(q_seed), frame))
        if self.fail is not None:
            raise self.fail
        return PoseIKResult(
            q=tuple(self.q),
            position_error_m=0.0001,
            orientation_error_rad=0.001,
            sigma_min=0.12,
            frame=frame or self.default_frame,
            solver_info={"iterations": 3, "max_joint_delta": 0.1},
        )


class PoseFakeDriver(FakeArmDriver):
    def __init__(self, solver=None, **kwargs) -> None:
        kwargs.setdefault("max_joint_speed", 0.5)
        kwargs.setdefault("q0", READY)
        super().__init__(**kwargs)
        self._solver = solver

    def pose_ik_solver(self):
        return self._solver


def make_cfg() -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.name = "Test Arm"
    cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=list(READY))
    cfg.driver.mode = "fake"
    cfg.station.control_hz = 50.0
    cfg.station.max_speed = 0.5
    return cfg


class ServiceMoveToolsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self._services: list[StationService] = []

    def tearDown(self) -> None:
        for svc in self._services:
            try:
                svc.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if self._old_home is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old_home
        self._tmp.cleanup()

    def _service(self, driver=None, **kwargs) -> StationService:
        cfg = kwargs.pop("cfg", None) or make_cfg()
        # Unique device id per service: LocalLock keys on device_id within one LITEARM_HOME.
        cfg.robot.id = f"dev_{len(self._services) + 1}"
        kwargs.setdefault("local", True)
        kwargs.setdefault("log_dir", self.tmp / "logs")
        kwargs.setdefault("policy_factory", lambda: (lambda obs: np.zeros(7)))
        svc = StationService(
            cfg,
            Credentials(),
            cfg_path=self.tmp / "station.yaml",
            creds_path=self.tmp / "credentials",
            driver=driver if driver is not None else FakeArmDriver(max_joint_speed=0.5, q0=READY),
            **kwargs,
        )
        self._services.append(svc)
        return svc

    def test_move_joint_opens_arm_on_demand_and_holds_target(self) -> None:
        cfg = make_cfg()
        cfg.driver.mode = "real"
        cfg.driver.plugin = ""
        driver = FakeArmDriver(max_joint_speed=0.5, q0=READY)
        svc = self._service(driver, cfg=cfg)
        svc.start()
        try:
            self.assertFalse(driver._opened)
            res = svc.move_joint({"joint1": 0.3})
            self.assertTrue(res["ok"], res)
            self.assertTrue(driver._opened)
            self.assertEqual(res["action"], "move_joint")
            self.assertEqual(res["reason"], "move_joint")
            self.assertAlmostEqual(res["target"][0], 0.3)
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "idle")
            self.assertEqual(snap["station"]["reason"], "move_joint")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if abs(svc.snapshot()["station"]["q"][0] - 0.3) < 0.02:
                    break
                time.sleep(0.02)
            self.assertAlmostEqual(svc.snapshot()["station"]["q"][0], 0.3, places=2)
            self.assertAlmostEqual(svc.snapshot()["station"]["target"][0], 0.3, places=6)
        finally:
            svc.shutdown()

    def test_move_joint_rejections_log_and_do_not_move(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.5, q0=READY)
        svc = self._service(driver)
        svc.start()
        self.assertTrue(svc.command("home")["ok"])
        for joints, speed, reason in [
            ({"joint1": 10.0}, None, "out_of_limits"),
            ([0.0] * 6, None, "invalid_target"),
            ({"joint1": 0.1}, 5.0, "invalid_speed"),
        ]:
            res = svc.move_joint(joints, speed=speed)
            self.assertFalse(res["ok"], (joints, speed, res))
            self.assertEqual(res["reason"], reason)
            self.assertEqual(res["action"], "move_joint")
        # IDLE keeps holding the home target; no rejected request moved the arm.
        snap = svc.snapshot()
        self.assertEqual(snap["station"]["reason"], "home")
        np.testing.assert_allclose(svc.controller.hold_target, READY)
        np.testing.assert_allclose(svc.snapshot()["station"]["target"], READY)
        np.testing.assert_allclose(driver.state()[1], READY, atol=1e-6)
        self.assertIn("move_joint rejected", " ".join(e["message"] for e in svc.logs_since(0)))

    def test_move_joint_dry_run_and_platform_guard(self) -> None:
        svc = self._service(dry_run=True)
        res = svc.move_joint({"joint1": 0.1})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "dry_run")
        self.assertIn("dry-run", res["message"])
        res = svc.move_pose([0.3, 0.0, 0.4])
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "dry_run")

        cfg = make_cfg()
        cfg.driver.mode = "real"
        cfg.driver.plugin = ""
        guarded = self._service(driver=FakeArmDriver(q0=READY), cfg=cfg, local=False)
        res = guarded.move_joint({"joint1": 0.1})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "platform_not_connected")
        res = guarded.move_pose([0.3, 0.0, 0.4])
        self.assertEqual(res["reason"], "platform_not_connected")

    def test_move_joint_arm_open_failure(self) -> None:
        class BrokenOpenDriver(FakeArmDriver):
            def open(self) -> None:
                raise RuntimeError("serial port missing")

        cfg = make_cfg()
        cfg.driver.mode = "real"
        cfg.driver.plugin = ""
        svc = self._service(BrokenOpenDriver(q0=READY), cfg=cfg)
        svc.start()
        res = svc.move_joint({"joint1": 0.1})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "arm_not_ready")
        self.assertIn("arm not ready", res["message"])

    def test_move_pose_mock_solver_success_and_keep_orientation(self) -> None:
        solver = MockPoseSolver()
        driver = PoseFakeDriver(solver)
        svc = self._service(driver)
        svc.start()
        try:
            res = svc.move_pose({"x": 0.3, "y": 0.0, "z": 0.4})
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["action"], "move_pose")
            self.assertEqual(res["reason"], "move_pose")
            self.assertEqual(res["orientation"], "current")
            self.assertEqual(res["frame"], "tool")
            # Orientation came from fk(seed_q); seed_q is the measured joint state.
            self.assertEqual(len(solver.solve_calls), 1)
            pose, seed, frame = solver.solve_calls[0]
            self.assertEqual(len(pose), 6)
            np.testing.assert_allclose(pose[:3], [0.3, 0.0, 0.4])
            np.testing.assert_allclose(pose[3:], [0.0, 0.0, 1.57])
            np.testing.assert_allclose(seed, READY, atol=0.02)
            self.assertEqual(frame, "tool")
            self.assertEqual(res["ik"]["sigma_min"], 0.12)
            self.assertAlmostEqual(res["ik"]["position_error_m"], 0.0001)
            np.testing.assert_allclose(res["target"], solver.q)
            self.assertEqual(svc.snapshot()["station"]["state"], "idle")
            self.assertEqual(svc.snapshot()["station"]["reason"], "move_pose")
            np.testing.assert_allclose(svc.controller.hold_target, solver.q)

            # Full pose with explicit frame and speed.
            res = svc.move_pose(
                {"x": 0.3, "y": 0.0, "z": 0.4, "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
                frame="flange",
                speed=0.2,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["orientation"], "given")
            self.assertEqual(res["frame"], "flange")
            self.assertAlmostEqual(res["speed"], 0.2)
            pose, _seed, frame = solver.solve_calls[1]
            self.assertEqual(frame, "flange")
            self.assertAlmostEqual(pose[3], 3.14)
            self.assertIn("move_pose", " ".join(e["message"] for e in svc.logs_since(0)))
        finally:
            svc.shutdown()

    def test_move_pose_error_paths(self) -> None:
        # Driver without pose IK.
        plain = self._service(FakeArmDriver(max_joint_speed=0.5, q0=READY))
        plain.start()
        res = plain.move_pose([0.3, 0.0, 0.4])
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "pose_ik_unavailable")

        # Solver failure (structured IK error keeps SDK diagnostics).
        solver = MockPoseSolver(
            fail=PoseIKError("near_singular", "目标接近奇异点", {"sdk_reason": "near_singular", "sigma_min": 0.01})
        )
        svc = self._service(PoseFakeDriver(solver))
        svc.start()
        res = svc.move_pose({"x": 0.3, "y": 0.0, "z": 0.4})
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "pose_ik_failed")
        self.assertEqual(res["ik_error"]["reason"], "near_singular")
        self.assertEqual(res["ik_error"]["sigma_min"], 0.01)
        self.assertEqual(svc.snapshot()["station"]["state"], "idle")
        self.assertNotEqual(svc.snapshot()["station"]["reason"], "move_pose")

        # Unavailable dependency.
        solver.fail = PoseIKError("unavailable", "no pinocchio")
        res = svc.move_pose([0.3, 0.0, 0.4])
        self.assertEqual(res["reason"], "pose_ik_unavailable")

        # Invalid frame / partial orientation / non-finite never reach the solver.
        solver.fail = None
        calls_before = len(solver.solve_calls)
        res = svc.move_pose([0.3, 0.0, 0.4], frame="world")
        self.assertEqual(res["reason"], "invalid_pose")
        res = svc.move_pose({"x": 0.3, "y": 0.0, "z": 0.4, "roll": 0.1})
        self.assertEqual(res["reason"], "invalid_pose")
        res = svc.move_pose([float("nan"), 0.0, 0.4])
        self.assertEqual(res["reason"], "invalid_pose")
        self.assertEqual(len(solver.solve_calls), calls_before)
        # Solver returning the wrong number of joints is a structured failure.
        solver.q = [0.0, 0.0, 0.0]
        res = svc.move_pose([0.3, 0.0, 0.4])
        self.assertEqual(res["reason"], "pose_ik_failed")
        self.assertEqual(len(solver.solve_calls), calls_before + 1)

    def test_move_pose_fk_unavailable_maps_to_pose_ik_unavailable(self) -> None:
        solver = MockPoseSolver()
        solver.fk = lambda q, frame=None: (_ for _ in ()).throw(PoseIKError("unavailable", "no pinocchio"))
        svc = self._service(PoseFakeDriver(solver))
        svc.start()
        res = svc.move_pose([0.3, 0.0, 0.4])
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "pose_ik_unavailable")
        self.assertEqual(solver.solve_calls, [])

    def test_motion_info_for_fake_and_pose_driver(self) -> None:
        svc = self._service(FakeArmDriver(max_joint_speed=0.5, q0=READY))
        svc.start()
        self.assertTrue(svc.command("home")["ok"])
        info = svc.motion_info()
        self.assertEqual(len(info["joint_names"]), 7)
        self.assertEqual(info["joint_names"][0], "joint1")
        self.assertEqual(len(info["joint_limits"]), 7)
        self.assertAlmostEqual(info["speed_limit"], 0.5)
        self.assertEqual(len(info["q"]), 7)
        self.assertTrue(info["can_move_joint"])
        self.assertFalse(info["pose_ik_available"])
        self.assertFalse(info["can_move_pose"])
        self.assertIsNone(info["end_effector"])
        self.assertEqual(info["pose_frames"], [])

        solver = MockPoseSolver()
        svc2 = self._service(PoseFakeDriver(solver))
        svc2.start()
        self.assertTrue(svc2.command("home")["ok"])
        info = svc2.motion_info()
        self.assertTrue(info["pose_ik_available"])
        self.assertTrue(info["can_move_pose"])
        self.assertEqual(info["pose_frames"], ["tool", "flange"])
        self.assertEqual(info["end_effector"]["frame"], "tool")
        self.assertEqual(info["end_effector"]["pose"], [0.0, 0.0, 0.5, 0.0, 0.0, 1.57])
        # Mock solver satisfies the protocol check.
        self.assertIsInstance(solver, PoseIKSolver)


@unittest.skipUnless(HAS_DRIVER_PLUGIN and HAS_LITEARM, "LiteArm driver/SDK not installed")
class LitearmIKAdapterTest(unittest.TestCase):
    SAFE_Q = [0.0, -0.5, 0.0, -1.0, 0.0, 0.5, 0.0]

    def _solver(self):
        from litearm_driver_litearm import LitearmArmDriver

        driver = LitearmArmDriver(read_only=True)
        return driver, driver.pose_ik_solver()

    def test_driver_exposes_cached_pose_solver_and_capability(self) -> None:
        driver, solver = self._solver()
        self.assertIs(driver.pose_ik_solver(), solver)
        self.assertEqual(tuple(solver.frames), ("tool", "flange"))
        self.assertEqual(solver.default_frame, "tool")
        caps = driver.capabilities()
        self.assertTrue(caps["pose_ik"])
        self.assertEqual(caps["pose_frames"], ["tool", "flange"])

    @unittest.skipUnless(HAS_PINOCCHIO, "pinocchio not installed")
    def test_sdk_ik_round_trip_and_frames(self) -> None:
        _driver, solver = self._solver()
        self.assertEqual(solver.available(), (True, ""))
        for frame in ("tool", "flange"):
            pose = solver.fk(self.SAFE_Q, frame=frame)
            self.assertEqual(len(pose), 6)
            sol = solver.solve(pose, self.SAFE_Q, frame=frame)
            self.assertIsInstance(sol, PoseIKResult)
            self.assertEqual(sol.frame, frame)
            self.assertEqual(len(sol.q), 7)
            self.assertLess(sol.position_error_m, 5e-4)
            self.assertLess(sol.orientation_error_rad, 5e-3)
            self.assertGreaterEqual(sol.sigma_min, 0.05)
            reached = solver.fk(sol.q, frame=frame)
            np.testing.assert_allclose(reached[:3], pose[:3], atol=5e-4)

    @unittest.skipUnless(HAS_PINOCCHIO, "pinocchio not installed")
    def test_sdk_ik_error_mapping(self) -> None:
        _driver, solver = self._solver()
        pose = solver.fk(self.SAFE_Q, frame="tool")
        with self.assertRaises(PoseIKError) as caught:
            solver.solve([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], self.SAFE_Q)
        self.assertEqual(caught.exception.reason, "no_solution")
        zero_pose = solver.fk([0.0] * 7, frame="tool")
        with self.assertRaises(PoseIKError) as caught:
            solver.solve(zero_pose, [0.0] * 7, frame="tool")
        self.assertEqual(caught.exception.reason, "near_singular")
        with self.assertRaises(PoseIKError) as caught:
            solver.solve(pose, self.SAFE_Q, frame="world")
        self.assertEqual(caught.exception.reason, "invalid_pose")
        with self.assertRaises(PoseIKError) as caught:
            solver.solve(pose, self.SAFE_Q[:6])
        self.assertEqual(caught.exception.reason, "dimension_mismatch")
        with self.assertRaises(PoseIKError) as caught:
            solver.solve([float("nan"), 0.0, 0.3, 0.0, 0.0, 0.0], self.SAFE_Q)
        self.assertEqual(caught.exception.reason, "invalid_pose")

    def test_missing_pinocchio_maps_to_unavailable(self) -> None:
        from litearm_driver_litearm.kinematics import LitearmPoseIKSolver

        class FailingArm:
            def __getattr__(self, name):
                if name == "kinematics":
                    raise ImportError("No module named 'pinocchio'")
                raise AttributeError(name)

        solver = LitearmPoseIKSolver(lambda: FailingArm(), joint_count=7)
        ok, reason = solver.available()
        self.assertFalse(ok)
        self.assertIn("pinocchio", reason)
        with self.assertRaises(PoseIKError) as caught:
            solver.solve([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], self.SAFE_Q)
        self.assertEqual(caught.exception.reason, "unavailable")
        with self.assertRaises(PoseIKError) as caught:
            solver.fk(self.SAFE_Q)
        self.assertEqual(caught.exception.reason, "unavailable")

    @unittest.skipUnless(HAS_PINOCCHIO, "pinocchio not installed")
    def test_service_move_pose_with_sdk_solver(self) -> None:
        _driver, solver = self._solver()
        driver = PoseFakeDriver(solver, q0=np.asarray(self.SAFE_Q, dtype=float))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = tmp.name
        self.addCleanup(
            lambda: os.environ.pop("LITEARM_HOME", None)
            if old_home is None
            else os.environ.__setitem__("LITEARM_HOME", old_home)
        )
        cfg = make_cfg()
        cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=list(self.SAFE_Q))
        svc = StationService(
            cfg,
            Credentials(),
            local=True,
            driver=driver,
            log_dir=Path(tmp.name) / "logs",
            policy_factory=lambda: (lambda obs: np.zeros(7)),
        )
        self.addCleanup(svc.shutdown)
        svc.start()
        self.assertTrue(svc.command("home")["ok"])
        target_pose = solver.fk(self.SAFE_Q, frame="tool")
        target = list(target_pose)
        target[0] += 0.005
        res = svc.move_pose(target, frame="tool", speed=0.2)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["action"], "move_pose")
        self.assertEqual(res["reason"], "move_pose")
        self.assertLess(res["ik"]["position_error_m"], 5e-4)
        self.assertGreaterEqual(res["ik"]["sigma_min"], 0.05)
        info = svc.motion_info()
        self.assertTrue(info["pose_ik_available"])
        self.assertTrue(info["can_move_pose"])
        self.assertIsNotNone(info["end_effector"])


if __name__ == "__main__":
    unittest.main()
