from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import numpy as np

from litearm_station.config import ArmConfig, Credentials, StationConfig
from litearm_station.contract import ContractResolver
from litearm_station.drivers.base import ActuatorSpec
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import create_policy
from litearm_station.policy_client import ContractSession, PolicyFatal
from litearm_station.settings import Settings
from litearm_station.station.controller import ControlConfig, StationController
from litearm_station.station.eef import (
    EefActionError,
    EefStateProvider,
    EefToJointMap,
    matrix_to_rpy,
    orientation_to_rpy,
    parse_eef_action_parts,
    quat_to_matrix,
    rot6_to_matrix,
    rotvec_to_matrix,
    rpy_to_matrix,
    rpy_to_rot6,
)
from litearm_station.station.kinematics import PoseIKError, PoseIKResult
from litearm_station.station.policy import PolicySelection
from litearm_station.station.state import StateResolver
from litearm_station.station.tasks import EmbodimentTask

READY7 = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0])
SPEC8 = tuple(ActuatorSpec(f"joint{i + 1}", "joint", -3.0, 3.0, 1.0) for i in range(7)) + (
    ActuatorSpec("gripper", "gripper", 0.0, 1.0, 1.0, "normalized"),
)
READY8 = np.r_[READY7, 0.0]
EEF_SPANS = [("right_eef_xyz", 0, 3), ("right_eef_rot6", 3, 9), ("right_grip", 9, 10)]


class MockSolver:
    frames = ("tool", "flange")
    default_frame = "tool"

    def __init__(self, q=None, fk_pose=None, fail=None):
        self.q = list(q if q is not None else [0.1] * 7)
        self.fk_pose = list(fk_pose if fk_pose is not None else [0.4, 0.0, 0.5, 0.0, 0.0, 0.0])
        self.fail = fail
        self.solve_calls = []
        self.fk_calls = []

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
            orientation_error_rad=0.0001,
            sigma_min=0.2,
            frame=frame or "tool",
        )


class PoseFakeDriver(FakeArmDriver):
    def __init__(self, solver, **kwargs):
        kwargs.setdefault("max_joint_speed", 0.5)
        kwargs.setdefault("q0", READY7)
        kwargs.setdefault("gripper_range", (0.0, 1.0))
        super().__init__(**kwargs)
        self._solver = solver

    def pose_ik_solver(self):
        return self._solver


def eef_row(xyz=(0.4, 0.0, 0.5), rpy=(0.0, 0.0, 0.0), grip=0.5):
    return np.r_[xyz, rpy_to_rot6(rpy), grip]


class RotationTest(unittest.TestCase):
    def test_rot6_rotvec_quat_rpy_round_trip(self) -> None:
        rpy = (0.3, -0.4, 0.8)
        rot6 = rpy_to_rot6(rpy)
        np.testing.assert_allclose(orientation_to_rpy(rot6, "rot6"), rpy, atol=1e-6)
        m = rpy_to_matrix(rpy)
        np.testing.assert_allclose(rot6_to_matrix(rot6), m, atol=1e-9)
        np.testing.assert_allclose(matrix_to_rpy(m), rpy, atol=1e-6)

        axis = np.array([1.0, 2.0, 3.0])
        axis = axis / np.linalg.norm(axis) * 0.7
        np.testing.assert_allclose(rotvec_to_matrix(axis), rpy_to_matrix((0, 0, 0)) @ rotvec_to_matrix(axis))
        rpy_from_axis = matrix_to_rpy(rotvec_to_matrix(axis))
        np.testing.assert_allclose(orientation_to_rpy(axis, "rotvec"), rpy_from_axis, atol=1e-9)

        # 90 degrees about z as quaternion (w,x,y,z)
        q = (np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))
        np.testing.assert_allclose(matrix_to_rpy(quat_to_matrix(q)), (0.0, 0.0, np.pi / 2), atol=1e-6)


class ParsePartsTest(unittest.TestCase):
    def test_parse_prefixes_and_validation(self) -> None:
        parts = parse_eef_action_parts(EEF_SPANS)
        self.assertEqual(parts["prefix"], "right")
        self.assertEqual(parts["xyz"][1:], (0, 3))
        self.assertEqual(parts["orientation"][1:], (3, 9))
        self.assertEqual(parts["grip"][1:], (9, 10))
        plain = parse_eef_action_parts([("eef_xyz", 0, 3), ("eef_rot6", 3, 9)])
        self.assertEqual(plain["prefix"], "")
        self.assertIsNone(plain["grip"])
        with self.assertRaises(EefActionError):
            parse_eef_action_parts([("right_eef_xyz", 0, 2)])
        with self.assertRaises(EefActionError):
            parse_eef_action_parts([("right_eef_xyz", 0, 3)])
        with self.assertRaises(EefActionError):
            parse_eef_action_parts([("right_eef_rot6", 0, 6)])
        other = parse_eef_action_parts(
            [("right_eef_xyz", 0, 3), ("right_eef_rotvec", 3, 6)], rotation="rot6"
        )
        self.assertEqual(other["rotation"], "rotvec")


class EefToJointMapTest(unittest.TestCase):
    def _mapper(self, solver, **cfg):
        eef_cfg = {"frame": "tool", "rotation": "rot6", "absolute": True}
        eef_cfg.update(cfg)
        return EefToJointMap(
            solver, SPEC8, action_spans=EEF_SPANS, eef_cfg=eef_cfg, ready=READY8
        )

    def test_absolute_chunk_seeds_rows_and_passes_gripper(self) -> None:
        solver = MockSolver(q=[0.2, 0.1, 0.0, -0.1, 0.0, 0.2, 0.0])
        mapper = self._mapper(solver)
        rows = np.vstack([eef_row(rpy=(0.1, 0.2, 0.3), grip=0.7), eef_row(rpy=(0.2, 0.0, -0.1), grip=0.2)])
        out = mapper.solve_chunk(rows, q_seed=READY8)
        self.assertEqual(out.shape, (2, 8))
        np.testing.assert_allclose(out[:, :7], np.tile(solver.q, (2, 1)))
        self.assertAlmostEqual(float(out[0, 7]), 0.7)
        self.assertAlmostEqual(float(out[1, 7]), 0.2)
        self.assertEqual(len(solver.solve_calls), 2)
        np.testing.assert_allclose(solver.solve_calls[0][0], [0.4, 0.0, 0.5, 0.1, 0.2, 0.3], atol=1e-6)
        self.assertEqual(solver.solve_calls[0][2], "tool")
        # Second row seeds from first solution (branch continuity).
        np.testing.assert_allclose(solver.solve_calls[1][1], solver.q)

    def test_delta_pose_applies_fk_and_accumulates(self) -> None:
        solver = MockSolver(q=[0.05] * 7, fk_pose=[0.4, 0.1, 0.5, 0.0, 0.0, 0.0])
        mapper = self._mapper(solver, absolute=False)
        row = eef_row(xyz=(0.01, 0.02, -0.03), rpy=(0.0, 0.0, np.pi / 2), grip=0.0)
        out = mapper.solve_chunk(row[None, :], q_seed=READY8)
        self.assertEqual(out.shape, (1, 8))
        pose = solver.solve_calls[0][0]
        np.testing.assert_allclose(pose[:3], [0.41, 0.12, 0.47], atol=1e-6)
        np.testing.assert_allclose(pose[3:], [0.0, 0.0, np.pi / 2], atol=1e-6)

    def test_tcp_offset_is_applied_for_state_and_actions(self) -> None:
        solver = MockSolver(q=[0.1] * 7, fk_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0])
        mapper = self._mapper(solver, tcp={"xyz": [0.0, 0.0, 0.02], "rpy": [0.0, 0.0, 0.0]})
        values = mapper.state_values([0.0] * 7)
        np.testing.assert_allclose(values["right_eef_xyz"], [0.4, 0.0, 0.52], atol=1e-9)
        mapper.solve_chunk(eef_row(xyz=(0.4, 0.0, 0.52))[None, :], q_seed=READY8)
        pose = solver.solve_calls[0][0]
        np.testing.assert_allclose(pose[:3], [0.4, 0.0, 0.5], atol=1e-9)

    def test_failure_modes_raise_policy_fatal_or_hold(self) -> None:
        solver = MockSolver(fail=PoseIKError("near_singular", "singular"))
        mapper = self._mapper(solver)
        with self.assertRaises(PolicyFatal) as caught:
            mapper.solve_chunk(eef_row()[None, :], q_seed=READY8)
        self.assertIn("near_singular", str(caught.exception))

        solver = MockSolver(fail=PoseIKError("no_solution", "no solution"))
        mapper = self._mapper(solver, ik={"on_failure": "hold"})
        out = mapper.solve_chunk(eef_row()[None, :], q_seed=READY8)
        np.testing.assert_allclose(out[0], READY8)

        solver = MockSolver(q=[1.0] * 7)
        mapper = self._mapper(solver, ik={"max_joint_delta": 0.2})
        with self.assertRaises(PolicyFatal) as caught:
            mapper.solve_chunk(eef_row()[None, :], q_seed=READY8)
        self.assertIn("branch_jump", str(caught.exception))

        solver = MockSolver(q=[4.0] * 7)
        mapper = self._mapper(solver, ik={"max_joint_delta": None})
        with self.assertRaises(PolicyFatal) as caught:
            mapper.solve_chunk(eef_row()[None, :], q_seed=READY8)
        self.assertIn("limit", str(caught.exception))

        solver = MockSolver(q=[0.0] * 3)
        mapper = self._mapper(solver)
        with self.assertRaises(PolicyFatal):
            mapper.solve_chunk(eef_row()[None, :], q_seed=READY8)

        with self.assertRaises(EefActionError):
            self._mapper(MockSolver(), frame="world")

    def test_state_provider_and_preflight(self) -> None:
        solver = MockSolver(fk_pose=[0.4, 0.1, 0.5, 0.0, 0.0, 0.0])
        driver = PoseFakeDriver(solver)
        mapper = self._mapper(solver)
        provider = EefStateProvider(driver, mapper)
        self.assertEqual(provider.parts(), {"right_eef_xyz": 3, "right_eef_rot6": 6})
        values = provider.read({"right_eef_xyz": 3, "right_eef_rot6": 6}, now=0.0)
        np.testing.assert_allclose(values["right_eef_xyz"], [0.4, 0.1, 0.5])
        np.testing.assert_allclose(values["right_eef_rot6"], rpy_to_rot6((0, 0, 0)))

        actuation = SPEC8
        resolver = StateResolver(driver, actuation=actuation, providers=[provider])
        self.assertIn("right_eef_xyz", resolver.available_parts())
        driver.open()
        scfg = StationConfig()
        scfg.robot.embodiment = "litearm"
        contract = ContractResolver(
            scfg,
            driver,
            resolver,
            actuation_spec=actuation,
        )
        cfg = {
            "state": {"arm_q": [0, 7], "right_eef_xyz": [7, 10], "right_eef_rot6": [10, 16]},
            "action": {"right_eef_xyz": [0, 3], "right_eef_rot6": [3, 9], "right_grip": [9, 10]},
            "video": {},
        }
        report = contract.report(None, embodiment_config=cfg, action_space="eef")
        self.assertTrue(report["ok"], report["errors"])
        driver.close()

    def test_controller_maps_eef_chunk_to_joint_rows(self) -> None:
        solver = MockSolver(q=[0.2, 0.1, 0.0, -0.1, 0.0, 0.15, 0.0])
        driver = PoseFakeDriver(solver)
        driver.open()
        mapper = self._mapper(solver)
        rows = np.vstack([eef_row(grip=0.6), eef_row(grip=0.4)])

        class EefPolicy:
            action_hz = 10.0
            action_space = "eef"
            embodiment_config = {
                "state": {"arm_q": [0, 7], "arm_dq": [7, 14]},
                "action": {"right_eef_xyz": [0, 3], "right_eef_rot6": [3, 9], "right_grip": [9, 10]},
                "video": {},
            }
            eef_mapper = mapper
            action_width = 10

            def __call__(self, obs):
                return rows.copy()

        policy = EefPolicy()
        ctrl = StationController(
            driver,
            READY8,
            ControlConfig(control_hz=50.0, max_speed=0.5, policy_action_hz=10.0),
            policy=policy,
            task=EmbodimentTask(8, [("arm_q", 0, 7), ("arm_dq", 7, 14)]),
            actuation_spec=SPEC8,
            action_dim=8,
        )
        ctrl.set_policy(policy)
        ctrl.start()
        try:
            ctrl.tick(READY8, np.zeros(8), now=0.0)
            self.assertEqual(ctrl.action_space, "eef")
            self.assertEqual(ctrl.raw_action_dim, 10)
            self.assertEqual(ctrl.chunk_player.chunk.horizon, 2)
            self.assertEqual(len(solver.solve_calls), 2)
            self.assertGreater(float(ctrl.target[7]), 0.0)
            self.assertLessEqual(float(ctrl.target[7]), 0.6 + 1e-9)
            np.testing.assert_allclose(ctrl.target[:7], READY7 + np.clip(solver.q - READY7, -0.01, 0.01))
        finally:
            driver.close()


class EefAdapterIntegrationTest(unittest.TestCase):
    def test_create_policy_registers_native_eef_mapper(self) -> None:
        state = {"opened": []}

        class DreamError(Exception):
            pass

        class DreamClient:
            def __init__(self, *, api_key):
                pass

            def get_models(self):
                return [
                    types.SimpleNamespace(
                        id="local/eef",
                        servable=True,
                        embodiment="litearm",
                        embodiment_config={
                            "state": {"arm_q": [0, 7], "arm_dq": [7, 14]},
                            "action": {
                                "right_eef_xyz": [0, 3],
                                "right_eef_rot6": [3, 9],
                                "right_grip": [9, 10],
                            },
                            "video": {},
                        },
                    )
                ]

            def policy(self, config):
                state["opened"].append(dict(config))

            def set_observation(self, frames, observation, *, timestamp=None):
                pass

            def get_action(self, commanded=None):
                return {
                    "per_key": {
                        "action.right_eef_xyz": [[0.4, 0.0, 0.5]],
                        "action.right_eef_rot6": [[1, 0, 0, 0, 1, 0]],
                        "action.right_grip": [[0.3]],
                    }
                }

            def reset_episode(self):
                pass

            def close(self):
                pass

        ns = types.SimpleNamespace(DreamError=DreamError, DreamClient=DreamClient)
        cfg = StationConfig()
        cfg.robot.embodiment = "litearm"
        cfg.driver.mode = "fake"
        cfg.arms["follower_l"] = ArmConfig(home=READY7.tolist())
        cfg.policy.checkpoint = "local/eef"
        cfg.policy.action_space = "eef"
        creds = Credentials(api_key="lta_key", api_url="https://platform.test")
        solver = MockSolver()
        driver = PoseFakeDriver(solver)
        with mock.patch.dict(sys.modules, {"dream": ns}), \
                mock.patch("litearm_station.policy_client.fetch_contract_extras", return_value={}):
            policy = create_policy(
                cfg,
                creds,
                READY8,
                selection=PolicySelection(checkpoint="local/eef", action_space="eef"),
                actuation_spec=SPEC8,
                action_width=8,
                driver=driver,
            )
        try:
            self.assertIsInstance(policy, ContractSession)
            self.assertEqual(policy.action_space, "eef")
            self.assertIs(policy.eef_mapper.native, True)
            self.assertEqual(policy.action_width, 10)
            obs = np.zeros(14)
            out = policy(obs)
            self.assertEqual(out.shape, (1, 10))
        finally:
            policy.close()


if __name__ == "__main__":
    unittest.main()
