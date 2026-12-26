"""Safety primitives shared by the station control loop."""

from __future__ import annotations

import numpy as np


class SafetyError(Exception):
    """A safety invariant was violated; motion must stop."""


class EmaJointTargets:
    """Policy action in [-1, 1] -> EMA-filtered joint targets in the safe window.

    Mirrors ``rebot_lab.policy_io.EmaJointTargets`` (Isaac Lab
    EMAJointPositionToLimitsAction, scale=1, rescale_to_limits=True).
    """

    def __init__(self, joint_limits: np.ndarray, alpha: float) -> None:
        limits = np.asarray(joint_limits, dtype=np.float64)
        if limits.ndim != 2 or limits.shape[1] != 2:
            raise SafetyError(f"joint_limits must be [N, 2], got {limits.shape}")
        self.lower = limits[:, 0]
        self.upper = limits[:, 1]
        if np.any(self.lower >= self.upper):
            raise SafetyError("joint_limits lower bound must be < upper bound")
        self.alpha = float(alpha)
        if not 0 < self.alpha <= 1:
            raise SafetyError(f"ema alpha must be in (0, 1], got {self.alpha}")
        n = self.lower.shape[0]
        self.prev_target = np.zeros(n)
        self.last_raw = np.zeros(n, dtype=np.float32)

    def reset(self, q_now: np.ndarray) -> None:
        self.prev_target = np.clip(np.asarray(q_now, dtype=np.float64), self.lower, self.upper)
        self.last_raw[:] = 0.0

    def __call__(self, raw_action: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if raw.shape != self.lower.shape:
            raise SafetyError(f"action must have {self.lower.shape[0]} values, got {raw.shape}")
        if not np.isfinite(raw).all():
            raise SafetyError("policy action contains non-finite values")
        a = np.clip(raw.astype(np.float64), -1.0, 1.0)
        target = (a + 1.0) * 0.5 * (self.upper - self.lower) + self.lower
        ema = self.alpha * target + (1.0 - self.alpha) * self.prev_target
        ema = np.clip(ema, self.lower, self.upper)
        self.prev_target = ema
        self.last_raw = raw.copy()
        return ema


def build_joint_limits(ready: np.ndarray, span: np.ndarray) -> np.ndarray:
    ready = np.asarray(ready, dtype=np.float64).reshape(-1)
    span = np.asarray(span, dtype=np.float64).reshape(-1)
    if ready.shape != span.shape:
        raise SafetyError(f"ready {ready.shape} and span {span.shape} differ")
    if not np.isfinite(ready).all() or not np.isfinite(span).all() or np.any(span <= 0):
        raise SafetyError("ready must be finite and span positive")
    return np.column_stack((ready - span, ready + span))


def slew_limit(current: np.ndarray, target: np.ndarray, max_delta: float) -> np.ndarray:
    delta = np.asarray(target, dtype=np.float64) - np.asarray(current, dtype=np.float64)
    return np.asarray(current, dtype=np.float64) + np.clip(delta, -max_delta, max_delta)


def clamp_target(q: np.ndarray, limits: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (limits.shape[0],) or not np.isfinite(arr).all():
        raise SafetyError(f"invalid joint target: {arr}")
    return np.clip(arr, limits[:, 0], limits[:, 1])
