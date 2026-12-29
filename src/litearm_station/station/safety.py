"""Safety primitives shared by the station control loop."""

from __future__ import annotations

import numpy as np


class SafetyError(Exception):
    """A safety invariant was violated; motion must stop."""


def slew_limit(current: np.ndarray, target: np.ndarray, max_delta: float) -> np.ndarray:
    delta = np.asarray(target, dtype=np.float64) - np.asarray(current, dtype=np.float64)
    return np.asarray(current, dtype=np.float64) + np.clip(delta, -max_delta, max_delta)


def clamp_target(q: np.ndarray, limits: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    if arr.shape != (limits.shape[0],) or not np.isfinite(arr).all():
        raise SafetyError(f"invalid joint target: {arr}")
    return np.clip(arr, limits[:, 0], limits[:, 1])
