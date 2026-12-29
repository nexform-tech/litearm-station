"""Paddle-frame kinematics helpers: damped least-squares IK and frame construction.

Pure numpy (runs in the system python next to the motor SDK).
"""

from __future__ import annotations

import numpy as np

from .urdf_fk import UrdfChain


def _rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def frame_from_normal(n: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
    """Rotation with z = n and x as close as possible to x_ref (no yaw change)."""
    z = n / np.linalg.norm(n)
    x = x_ref - (x_ref @ z) * z
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


class PaddleIK:
    """Damped least-squares IK of the paddle frame (position + orientation), numeric Jacobian (6 FK, ~0.6 ms)."""

    def __init__(self, chain: UrdfChain, limits: np.ndarray, w_pos: float = 1.0, w_rot: float = 0.15,
                 damping: float = 1e-3):
        self.chain, self.lim = chain, np.asarray(limits, float)
        self.W = np.diag([w_pos] * 3 + [w_rot] * 3)  # 1 rad of orientation error ~ 0.15 m of position error
        self.damping = damping

    def fk(self, q):
        T = self.chain.fk(q)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def _err(self, q, p_des, R_des):
        p, R = self.fk(q)
        return np.r_[p_des - p, _rotvec(R_des @ R.T)]

    def solve(self, q0, p_des, R_des, iters: int = 3, eps: float = 1e-5):
        q = np.asarray(q0, float).copy()
        for _ in range(iters):
            e = self._err(q, p_des, R_des)
            J = np.zeros((6, len(q)))
            p0, R0 = self.fk(q)
            for i in range(len(q)):
                dq = q.copy()
                dq[i] += eps
                p1, R1 = self.fk(dq)
                J[:3, i] = (p1 - p0) / eps
                J[3:, i] = _rotvec(R1 @ R0.T) / eps
            JW = self.W @ J
            q = q + np.linalg.solve(JW.T @ JW + self.damping * np.eye(len(q)), JW.T @ (self.W @ e))
            q = np.clip(q, self.lim[:, 0], self.lim[:, 1])
        return q, self._err(q, p_des, R_des)
