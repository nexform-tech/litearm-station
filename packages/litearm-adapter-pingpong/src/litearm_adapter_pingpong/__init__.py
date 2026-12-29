"""Ping-pong action adapter plugin.

Implements the exact deployment post-processing previously embedded in the
station core:

    raw -> * action_scale (0.85) -> clip(-1, 1) -> EMA(alpha=0.3)
        -> clip to [ready - span, ready + span] -> slew <= dt * max_speed
        -> subtract level_offset

The numerical behaviour is bit-aligned with ``rebot_lab.policy_io.EmaJointTargets``
and ``real/litearm_deploy_bounce.py``.  All values (span, action_scale,
ema_alpha, max_speed, control_hz/control_dt, level_offset, ready) come from
adapter configuration; the core control loop remains unaware of them.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from litearm_station.actions import ActionAdapterError, BaseActionAdapter

DEFAULT_SPAN = (0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16)


class EmaJointTargets:
    """Normalized action in [-1, 1] -> EMA-filtered joint targets in a limits box.

    Mirrors ``rebot_lab.policy_io.EmaJointTargets`` (scale=1,
    rescale_to_limits=True).
    """

    def __init__(self, joint_limits: np.ndarray, alpha: float) -> None:
        limits = np.asarray(joint_limits, dtype=np.float64)
        if limits.ndim != 2 or limits.shape[1] != 2:
            raise ActionAdapterError(f"joint_limits must be [N, 2], got {limits.shape}")
        self.lower = limits[:, 0]
        self.upper = limits[:, 1]
        if np.any(self.lower >= self.upper):
            raise ActionAdapterError("joint_limits lower bound must be < upper bound")
        self.alpha = float(alpha)
        if not 0 < self.alpha <= 1:
            raise ActionAdapterError(f"ema alpha must be in (0, 1], got {self.alpha}")
        n = self.lower.shape[0]
        self.prev_target = np.zeros(n)
        self.last_raw = np.zeros(n, dtype=np.float32)

    def reset(self, q_now: np.ndarray) -> None:
        self.prev_target = np.clip(np.asarray(q_now, dtype=np.float64), self.lower, self.upper)
        self.last_raw[:] = 0.0

    def __call__(self, raw_action: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if raw.shape != self.lower.shape:
            raise ActionAdapterError(f"action must have {self.lower.shape[0]} values, got {raw.shape}")
        if not np.isfinite(raw).all():
            raise ActionAdapterError("policy action contains non-finite values")
        a = np.clip(raw.astype(np.float64), -1.0, 1.0)
        target = (a + 1.0) * 0.5 * (self.upper - self.lower) + self.lower
        ema = self.alpha * target + (1.0 - self.alpha) * self.prev_target
        ema = np.clip(ema, self.lower, self.upper)
        self.prev_target = ema
        self.last_raw = raw.copy()
        return ema


class PingpongActionAdapter(BaseActionAdapter):
    name = "pingpong"
    plugin_name = "litearm-adapter-pingpong"
    embodiments = ("litearm-pingpong", "litearm")
    action_spaces = ("joint",)

    def __init__(self) -> None:
        super().__init__()
        self.n = 0
        self.span = np.zeros(0)
        self.action_scale = 0.85
        self.ema_alpha = 0.3
        self.max_speed = 1.0
        self.control_dt = 0.02
        self.level_offset = np.zeros(0)
        self.ready = np.zeros(0)
        self._ema: EmaJointTargets | None = None
        self._target_model = np.zeros(0)

    def supports_model(self, contract: Mapping[str, Any] | None) -> bool:
        if not isinstance(contract, Mapping):
            return True
        action = contract.get("action")
        if not isinstance(action, Mapping) or not action:
            return True
        names = [str(k) for k in action.keys()]
        if any("bounce" in name.lower() for name in names):
            return True
        if any("grip" in name.lower() for name in names):
            return False
        return len(names) <= 1

    def configure(
        self,
        *,
        model: Any,
        actuation: Sequence[Any],
        config: Mapping[str, Any],
    ) -> None:
        super().configure(model=model, actuation=actuation, config=config)
        actuation = tuple(actuation)
        if any(getattr(a, "kind", "joint") != "joint" for a in actuation):
            raise ActionAdapterError(
                "pingpong adapter expects joint-only actuation; disable the gripper actuator"
            )
        n = len(actuation)
        if n < 1:
            raise ActionAdapterError("pingpong adapter needs at least one joint")
        self.n = n
        cfg = self.config
        ready = cfg.get("ready")
        if ready is None:
            ready = cfg.get("home")
        if ready is None:
            raise ActionAdapterError("pingpong adapter config requires 'ready' (or 'home') joint pose")
        ready_arr = np.asarray(ready, dtype=np.float64).reshape(-1)
        if ready_arr.shape != (n,):
            raise ActionAdapterError(
                f"ready pose has {ready_arr.size} values, expected {n}"
            )
        self.ready = ready_arr.copy()
        span = cfg.get("span", cfg.get("bounce_span"))
        if span is None:
            span_arr = np.full(n, 0.15, dtype=np.float64)
            default = np.asarray(DEFAULT_SPAN, dtype=np.float64)
            if n == default.size:
                span_arr = default.copy()
            elif n < default.size:
                span_arr = default[:n].copy()
        else:
            span_arr = np.asarray(span, dtype=np.float64).reshape(-1)
            if span_arr.size == 1:
                span_arr = np.full(n, float(span_arr[0]), dtype=np.float64)
        if span_arr.shape != (n,) or not np.isfinite(span_arr).all() or np.any(span_arr <= 0):
            raise ActionAdapterError(f"span must be {n} positive numbers, got {span}")
        self.span = span_arr
        self.action_scale = float(cfg.get("action_scale", 0.85))
        if not 0 < self.action_scale <= 1.0:
            raise ActionAdapterError(f"action_scale must be in (0, 1], got {self.action_scale}")
        self.ema_alpha = float(cfg.get("ema_alpha", 0.3))
        if not 0 < self.ema_alpha <= 1.0:
            raise ActionAdapterError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")
        self.max_speed = float(cfg.get("max_speed", 1.0))
        if self.max_speed <= 0:
            raise ActionAdapterError(f"max_speed must be > 0, got {self.max_speed}")
        if cfg.get("control_dt") is not None:
            self.control_dt = float(cfg["control_dt"])
        else:
            control_hz = float(cfg.get("control_hz", 50.0))
            self.control_dt = 1.0 / control_hz
        if self.control_dt <= 0:
            raise ActionAdapterError(f"control_dt must be > 0, got {self.control_dt}")
        offset = cfg.get("level_offset", 0.0)
        offset_arr = np.asarray(offset, dtype=np.float64).reshape(-1)
        if offset_arr.size == 1:
            offset_arr = np.full(n, float(offset_arr[0]), dtype=np.float64)
        if offset_arr.shape != (n,) or not np.isfinite(offset_arr).all():
            raise ActionAdapterError(f"level_offset must be {n} numbers, got {offset}")
        self.level_offset = offset_arr.copy()
        limits = np.column_stack((self.ready - self.span, self.ready + self.span))
        self._ema = EmaJointTargets(limits, self.ema_alpha)
        self.reset()

    def reset(self) -> None:
        if self._ema is None or self.n == 0:
            return
        self._target_model = self.ready.copy()
        self._ema.reset(self._target_model)

    def to_target(
        self, contract_action: np.ndarray, *, obs: Mapping[str, Any], now: float
    ) -> np.ndarray:
        if self._ema is None:
            raise ActionAdapterError("pingpong adapter is not configured")
        row = np.asarray(contract_action, dtype=np.float64).reshape(-1)
        if row.shape != (self.n,):
            raise ActionAdapterError(
                f"action width {row.size} does not match joint count {self.n}"
            )
        if not np.isfinite(row).all():
            raise ActionAdapterError("contract action contains non-finite values")
        scaled = np.clip(row * self.action_scale, -1.0, 1.0)
        filtered = self._ema(scaled)
        rate = self.control_dt * self.max_speed
        self._target_model = self._target_model + np.clip(
            filtered - self._target_model, -rate, rate
        )
        return self._target_model - self.level_offset

    def observation_parts(
        self, *, obs_contract: Mapping[str, Any], now: float
    ) -> dict[str, np.ndarray]:
        if self._ema is None:
            return {}
        return {"last_action": self._ema.last_raw.copy()}


def create(ctx: Any) -> PingpongActionAdapter:
    """Entry point factory for ``pingpong`` / ``litearm-adapter-pingpong``."""
    return PingpongActionAdapter()


__all__ = ["DEFAULT_SPAN", "EmaJointTargets", "PingpongActionAdapter", "create"]
