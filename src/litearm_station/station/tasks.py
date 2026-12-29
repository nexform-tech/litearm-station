"""Task plugins: observation construction driven by embodiment + model schema (B14).

The legacy ping-pong bounce task builds the 27-dim observation used by the existing
model-online checkpoint.  ``GenericTask`` builds observations for any embodiment and
model ``observation_schema``; actions are mapped through ``action_schema``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..embodiment import EmbodimentDescription, resolve_embodiment
from .safety import SafetyError

OBS_DIM = 27
DEFAULT_GENERIC_PARTS = ("joint_pos", "joint_vel", "last_action")


class Task:
    name = "task"
    requires_ball = False

    def __init__(self, action_dim: int, observation_dim: int) -> None:
        self.action_dim = int(action_dim)
        self.observation_dim = int(observation_dim)

    def build_obs(
        self,
        *,
        q: np.ndarray,
        dq: np.ndarray,
        ready: np.ndarray,
        ready_center: np.ndarray,
        last_raw: np.ndarray,
        ball_pos: np.ndarray | None,
        ball_vel: np.ndarray | None,
    ) -> np.ndarray | None:
        raise NotImplementedError

    def accepts_ball(self) -> bool:
        return False


class BounceTask(Task):
    """Legacy 27-dim ping-pong observation (q-ready, dq, ball-center, ball_vel, last_raw)."""

    name = "bounce"
    requires_ball = True

    def __init__(self, joint_count: int = 7) -> None:
        super().__init__(joint_count, 3 * joint_count + 6)

    def build_obs(
        self,
        *,
        q: np.ndarray,
        dq: np.ndarray,
        ready: np.ndarray,
        ready_center: np.ndarray,
        last_raw: np.ndarray,
        ball_pos: np.ndarray | None,
        ball_vel: np.ndarray | None,
    ) -> np.ndarray | None:
        if ball_pos is None or ball_vel is None:
            return None
        obs = np.concatenate(
            (
                np.asarray(q, dtype=np.float64) - ready,
                np.asarray(dq, dtype=np.float64),
                np.asarray(ball_pos, dtype=np.float64) - ready_center,
                np.asarray(ball_vel, dtype=np.float64),
                np.asarray(last_raw, dtype=np.float64),
            )
        )
        if obs.shape != (self.observation_dim,) or not np.isfinite(obs).all():
            raise SafetyError("observation is invalid or non-finite")
        return obs.astype(np.float32)


def _parts_from_schema(schema: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if schema is None:
        return [{"name": name} for name in DEFAULT_GENERIC_PARTS]
    if not isinstance(schema, Mapping):
        raise SafetyError("observation_schema must be a mapping")
    kind = schema.get("type")
    if kind == "bounce-27":
        return [{"name": "bounce"}]
    raw_parts = schema.get("parts")
    if raw_parts is None:
        return [{"name": name} for name in DEFAULT_GENERIC_PARTS]
    if isinstance(raw_parts, (str, bytes)) or not isinstance(raw_parts, Sequence):
        raise SafetyError("observation_schema.parts must be a list")
    parts: list[dict[str, Any]] = []
    for item in raw_parts:
        if isinstance(item, str):
            parts.append({"name": item})
        elif isinstance(item, Mapping) and isinstance(item.get("name"), str):
            parts.append(dict(item))
        else:
            raise SafetyError(f"invalid observation_schema part: {item!r}")
    if not parts:
        raise SafetyError("observation_schema.parts must not be empty")
    return parts


def normalize_action_schema(raw: Mapping[str, Any] | None) -> dict[str, int] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise SafetyError("action_schema must be a mapping")
    schema: dict[str, int] = {}
    parts = raw.get("parts") if isinstance(raw.get("parts"), Mapping) else raw
    for key, value in parts.items():
        if key in ("type", "dim"):
            continue
        if isinstance(value, Mapping):
            width = value.get("dim", value.get("width"))
        else:
            width = value
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            continue
        schema[str(key)] = width
    return schema or None


def map_action_row(
    raw: np.ndarray,
    *,
    joint_count: int,
    action_schema: Mapping[str, Any] | None = None,
    action_space: str = "joint",
    eef_mapper=None,
    obs: np.ndarray | None = None,
) -> np.ndarray:
    """Maps a model action row to a normalized joint action for the controller."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise SafetyError(f"action row must be 1-D, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise SafetyError("policy action contains non-finite values")
    if action_space == "eef":
        if eef_mapper is None:
            raise SafetyError("action_space 'eef' requires an explicit EEF->joint mapping")
        mapped = np.asarray(
            eef_mapper(arr, np.zeros(1) if obs is None else obs), dtype=np.float64
        ).reshape(-1)
        if mapped.shape != (joint_count,):
            raise SafetyError(
                f"eef->joint mapper returned shape {mapped.shape}, expected ({joint_count},)"
            )
        return mapped
    schema = normalize_action_schema(action_schema)
    if schema:
        if "joint" in schema:
            width = schema["joint"]
            if width != joint_count:
                raise SafetyError(
                    f"action_schema.joint width {width} does not match joint_count {joint_count}"
                )
            return arr[:width]
        first = next(iter(schema.values()))
        if first >= joint_count:
            return arr[:joint_count]
    if arr.shape[0] < joint_count:
        raise SafetyError(
            f"policy action has {arr.shape[0]} values, expected at least {joint_count}"
        )
    return arr[:joint_count]


class GenericTask(Task):
    """Observation vector driven by the embodiment and the model's observation_schema."""

    name = "generic"
    requires_ball = False

    def __init__(
        self,
        embodiment: EmbodimentDescription,
        *,
        observation_schema: Mapping[str, Any] | None = None,
        action_schema: Mapping[str, Any] | None = None,
    ) -> None:
        self.embodiment = embodiment
        self.parts = _parts_from_schema(observation_schema)
        self.observation_schema = dict(observation_schema or {})
        self.centered = bool(self.observation_schema.get("center", False))
        self.action_schema = normalize_action_schema(action_schema)
        self.joint_count = embodiment.joint_count
        dims = [self._part_dim(part) for part in self.parts]
        declared = self.observation_schema.get("dim")
        total = int(sum(dims))
        if isinstance(declared, int) and declared > 0 and declared != total:
            raise SafetyError(
                f"observation_schema.dim {declared} does not match built observation dim {total}"
            )
        super().__init__(self.joint_count, total)

    def _part_dim(self, part: Mapping[str, Any]) -> int:
        name = part.get("name")
        if "dim" in part and isinstance(part["dim"], int):
            return int(part["dim"])
        n = self.joint_count
        return {
            "bounce": 3 * n + 6,
            "joint_pos": n,
            "joint_vel": n,
            "last_action": n,
            "ball_pos": 3,
            "ball_vel": 3,
        }.get(str(name), 0)

    def accepts_ball(self) -> bool:
        return any(p.get("name") in ("ball_pos", "ball_vel", "bounce") for p in self.parts)

    def build_obs(
        self,
        *,
        q: np.ndarray,
        dq: np.ndarray,
        ready: np.ndarray,
        ready_center: np.ndarray,
        last_raw: np.ndarray,
        ball_pos: np.ndarray | None,
        ball_vel: np.ndarray | None,
    ) -> np.ndarray | None:
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        dq_arr = np.asarray(dq, dtype=np.float64).reshape(-1)
        last = np.asarray(last_raw, dtype=np.float64).reshape(-1)
        if q_arr.shape != (self.joint_count,) or dq_arr.shape != (self.joint_count,):
            raise SafetyError(
                f"state has {q_arr.shape}/{dq_arr.shape}, expected ({self.joint_count},)"
            )
        segments: list[np.ndarray] = []
        for part in self.parts:
            name = str(part.get("name"))
            scale = float(part.get("scale", 1.0))
            if name == "bounce":
                if ball_pos is None or ball_vel is None:
                    return None
                segments.extend(
                    [
                        q_arr - ready,
                        dq_arr,
                        np.asarray(ball_pos, dtype=np.float64) - ready_center,
                        np.asarray(ball_vel, dtype=np.float64),
                        last,
                    ]
                )
            elif name == "joint_pos":
                segments.append((q_arr - ready) if self.centered or part.get("center") else q_arr)
            elif name == "joint_vel":
                segments.append(dq_arr)
            elif name == "last_action":
                segments.append(last)
            elif name in ("ball_pos", "ball_vel"):
                if ball_pos is None or ball_vel is None:
                    return None
                val = np.asarray(ball_pos if name == "ball_pos" else ball_vel, dtype=np.float64)
                if name == "ball_pos":
                    val = val - ready_center
                segments.append(val)
            else:
                dim = self._part_dim(part)
                if dim <= 0:
                    raise SafetyError(f"unknown observation_schema part {name!r}")
                segments.append(np.zeros(dim, dtype=np.float64))
            if scale != 1.0:
                segments[-1] = segments[-1] * scale
        obs = np.concatenate(segments) if segments else np.zeros(0)
        if obs.shape != (self.observation_dim,) or not np.isfinite(obs).all():
            raise SafetyError(
                f"observation has shape {obs.shape}, expected ({self.observation_dim},) finite"
            )
        return obs.astype(np.float32)


def make_task(
    embodiment_id: str | None,
    *,
    joint_count: int,
    ready: np.ndarray,
    ready_center: np.ndarray,
    observation_schema: Mapping[str, Any] | None = None,
    action_schema: Mapping[str, Any] | None = None,
) -> Task:
    key = (embodiment_id or "").strip()
    schema_type = (observation_schema or {}).get("type") if isinstance(observation_schema, Mapping) else None
    bounce = key in ("", "litearm", "litearm-pingpong") and schema_type in (None, "bounce-27")
    if bounce and observation_schema is None and action_schema is None:
        return BounceTask(joint_count)
    if bounce:
        return BounceTask(joint_count)
    try:
        desc = resolve_embodiment(key, joint_count=joint_count)
    except Exception:
        desc = EmbodimentDescription(
            id=key or "generic",
            joints=tuple(
                __import__("litearm_station.embodiment", fromlist=["JointSpec"]).JointSpec(
                    f"joint{i + 1}", -np.pi, np.pi
                )
                for i in range(joint_count)
            ),
        )
    return GenericTask(
        desc,
        observation_schema=observation_schema,
        action_schema=action_schema,
    )


__all__ = [
    "BounceTask",
    "DEFAULT_GENERIC_PARTS",
    "GenericTask",
    "OBS_DIM",
    "Task",
    "make_task",
    "map_action_row",
    "normalize_action_schema",
]
