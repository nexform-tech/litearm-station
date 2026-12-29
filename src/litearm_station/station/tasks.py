"""Observation assembly driven by model contracts (``embodiment_config``).

``EmbodimentTask`` builds the flat state vector in the order of the model's
``embodiment_config.state`` spans from a mapping of state part values supplied
by :class:`litearm_station.observations.ObservationPipeline`.  Nothing here
knows a specific task or robot.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .safety import SafetyError

DEFAULT_GENERIC_PARTS = ("joint_pos", "joint_vel", "last_action")

# Core state part names (kept here for callers that inspect task requirements).
_CORE_STATE_PARTS = {
    "arm_q": "q",
    "joint_pos": "q",
    "arm_dq": "dq",
    "joint_vel": "dq",
    "last_action": "last_action",
}


def parse_state_spans(config: Mapping[str, Any] | None) -> list[tuple[str, int, int]]:
    """Parses ``embodiment_config.state`` into ordered ``(name, start, end)`` spans."""
    if not isinstance(config, Mapping):
        return []
    state = config.get("state")
    if not isinstance(state, Mapping) or not state:
        return []
    spans: list[tuple[str, int, int]] = []
    for name, span in state.items():
        if not isinstance(name, str) or not name:
            raise SafetyError(f"embodiment_config.state part name must be a non-empty string: {name!r}")
        parsed = _span(name, span, "state")
        spans.append((name, parsed[0], parsed[1]))
    spans.sort(key=lambda item: item[1])
    return spans


def parse_action_spans(config: Mapping[str, Any] | None) -> list[tuple[str, int, int]]:
    """Parses ``embodiment_config.action`` into ordered ``(name, start, end)`` spans."""
    if not isinstance(config, Mapping):
        return []
    action = config.get("action")
    if not isinstance(action, Mapping) or not action:
        return []
    spans: list[tuple[str, int, int]] = []
    for name, span in action.items():
        if not isinstance(name, str) or not name:
            raise SafetyError(f"embodiment_config.action part name must be a non-empty string: {name!r}")
        parsed = _span(name, span, "action")
        spans.append((name, parsed[0], parsed[1]))
    spans.sort(key=lambda item: item[1])
    return spans


def _span(name: str, span: Any, group: str) -> tuple[int, int]:
    if (
        not isinstance(span, (list, tuple))
        or len(span) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in span)
    ):
        raise SafetyError(f"embodiment_config.{group}.{name} must be [start, end] integers, got {span!r}")
    start, end = int(span[0]), int(span[1])
    if start < 0 or end <= start:
        raise SafetyError(f"embodiment_config.{group}.{name} has invalid span {span!r}")
    return start, end


def validate_state_spans(spans: Sequence[tuple[str, int, int]]) -> int:
    """Checks that spans tile ``[0, width)`` with no gap or overlap; returns width."""
    cursor = 0
    for name, start, end in spans:
        if start != cursor:
            raise SafetyError(
                f"embodiment_config.state part {name!r} starts at {start}, expected {cursor} "
                "(parts must tile the state vector with no gap or overlap)"
            )
        cursor = end
    return cursor


class Task:
    name = "task"

    def __init__(self, action_dim: int, observation_dim: int) -> None:
        self.action_dim = int(action_dim)
        self.observation_dim = int(observation_dim)

    def build_obs(self, *, observations: Mapping[str, Any] | None = None, **kwargs: Any) -> np.ndarray | None:
        raise NotImplementedError

    def required_state_parts(self) -> set[str]:
        return set()

    def required_parts(self) -> dict[str, int]:
        return {}


class EmbodimentTask(Task):
    """Observation vector assembled from an embodiment config's state spans."""

    name = "embodiment"

    def __init__(self, action_dim: int, state_spans: Sequence[tuple[str, int, int]]) -> None:
        self.action_dim = int(action_dim)
        self.state_spans = list(state_spans)
        self.width = validate_state_spans(self.state_spans)
        super().__init__(self.action_dim, self.width)

    @classmethod
    def from_config(cls, action_dim: int, config: Mapping[str, Any] | None) -> "EmbodimentTask":
        return cls(action_dim, parse_state_spans(config))

    def required_parts(self) -> dict[str, int]:
        return {name: end - start for name, start, end in self.state_spans}

    def required_state_parts(self) -> set[str]:
        return {name for name, _, _ in self.state_spans}

    def _value(
        self,
        name: str,
        width: int,
        *,
        observations: Mapping[str, Any] | None,
        q: np.ndarray | None,
        dq: np.ndarray | None,
        last_raw: np.ndarray | None,
    ) -> np.ndarray | None:
        value: Any = None
        if observations is not None and name in observations:
            value = observations[name]
        else:
            source = _CORE_STATE_PARTS.get(name)
            if source == "q":
                value = q
            elif source == "dq":
                value = dq
            elif source == "last_action":
                value = last_raw
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.shape != (width,):
            raise SafetyError(
                f"state part {name!r} has {arr.shape[0]} values, embodiment config expects {width}"
            )
        if not np.isfinite(arr).all():
            raise SafetyError(f"state part {name!r} contains non-finite values")
        return arr

    def build_obs(
        self,
        q: np.ndarray | None = None,
        dq: np.ndarray | None = None,
        *,
        ready: np.ndarray | None = None,
        ready_center: np.ndarray | None = None,
        last_raw: np.ndarray | None = None,
        observations: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        q_arr = None if q is None else np.asarray(q, dtype=np.float64).reshape(-1)
        dq_arr = None if dq is None else np.asarray(dq, dtype=np.float64).reshape(-1)
        last_arr = None if last_raw is None else np.asarray(last_raw, dtype=np.float64).reshape(-1)
        segments: list[np.ndarray] = []
        for name, start, end in self.state_spans:
            width = end - start
            value = self._value(
                name,
                width,
                observations=observations,
                q=q_arr,
                dq=dq_arr,
                last_raw=last_arr,
            )
            if value is None:
                return None
            segments.append(value)
        obs = np.concatenate(segments) if segments else np.zeros(0)
        if obs.shape != (self.observation_dim,) or not np.isfinite(obs).all():
            raise SafetyError(
                f"observation has shape {obs.shape}, expected ({self.observation_dim},) finite"
            )
        return obs.astype(np.float32)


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
    expected_dim: int | None = None,
) -> np.ndarray:
    """Validates a contract action row against the expected actuator width.

    No dimension truncation is performed: a width mismatch raises
    :class:`SafetyError` and callers must reject the model/inference.
    """
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if not np.isfinite(arr).all():
        raise SafetyError("policy action contains non-finite values")
    expected = int(expected_dim) if expected_dim is not None else int(joint_count)
    if action_space == "eef":
        if eef_mapper is None:
            raise SafetyError("action_space 'eef' requires an explicit EEF->joint mapping")
        mapped = np.asarray(
            eef_mapper(arr, np.zeros(1) if obs is None else obs), dtype=np.float64
        ).reshape(-1)
        if mapped.shape != (expected,):
            raise SafetyError(
                f"eef->joint mapper returned shape {mapped.shape}, expected ({expected},)"
            )
        return mapped
    schema = normalize_action_schema(action_schema)
    if schema:
        if "joint" in schema and schema["joint"] != expected:
            raise SafetyError(
                f"action_schema.joint width {schema['joint']} does not match expected {expected}"
            )
        total = sum(schema.values())
        if total != arr.size:
            raise SafetyError(
                f"policy action has {arr.size} values, action_schema declares {total}"
            )
    if arr.shape[0] != expected:
        raise SafetyError(
            f"policy action has {arr.shape[0]} values, expected {expected} "
            "(no truncation or guessing)"
        )
    return arr


def legacy_embodiment_config(
    observation_schema: Mapping[str, Any] | None = None,
    action_schema: Mapping[str, Any] | None = None,
    action_width: int = 7,
    *,
    joint_count: int | None = None,
) -> dict[str, Any]:
    """Migration fallback when a model record has no ``embodiment_config``.

    Builds ``state``/``action`` part spans from legacy station.yaml schema
    fields.  Video roles are only declared when explicitly provided by the
    schema; no camera role is hard-coded.
    """
    n = int(action_width)
    joints = int(joint_count) if joint_count is not None else n
    parts: list[str] = []
    if isinstance(observation_schema, Mapping):
        raw = observation_schema.get("parts")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for item in raw:
                name = item.get("name") if isinstance(item, Mapping) else item
                if isinstance(name, str) and name:
                    parts.append(name)
        elif observation_schema.get("type") == "bounce-27":  # legacy alias
            parts = ["joint_pos", "joint_vel", "ball_pos", "ball_vel", "last_action"]
    if not parts:
        parts = ["joint_pos", "joint_vel", "last_action"]
    widths = {
        "joint_pos": joints,
        "joint_vel": joints,
        "arm_q": joints,
        "arm_dq": joints,
        "last_action": n,
        "ball_pos": 3,
        "ball_vel": 3,
    }
    state: dict[str, list[int]] = {}
    cursor = 0
    for name in parts:
        mapped = {"joint_pos": "arm_q", "joint_vel": "arm_dq"}.get(name, name)
        width = widths.get(mapped)
        if width is None:
            continue
        state[mapped] = [cursor, cursor + width]
        cursor += width
    action = {"joint": [0, n]}
    normalized = normalize_action_schema(action_schema)
    if normalized:
        action = {}
        cursor = 0
        for part, width in normalized.items():
            action[part] = [cursor, cursor + width]
            cursor += width
    video: dict[str, str] = {}
    if isinstance(observation_schema, Mapping) and isinstance(observation_schema.get("video"), Mapping):
        video = dict(observation_schema["video"])
    return {"state": state, "action": action, "video": video}


def make_task(
    embodiment_id: str | None,
    *,
    joint_count: int,
    ready: np.ndarray | None = None,
    ready_center: np.ndarray | None = None,
    observation_schema: Mapping[str, Any] | None = None,
    action_schema: Mapping[str, Any] | None = None,
    embodiment_config: Mapping[str, Any] | None = None,
    action_width: int | None = None,
) -> Task:
    config = embodiment_config
    if isinstance(config, Mapping) and parse_state_spans(config):
        action_spans = parse_action_spans(config)
        width = validate_state_spans(action_spans) if action_spans else int(action_width or joint_count)
        return EmbodimentTask(width, parse_state_spans(config))
    fallback = legacy_embodiment_config(
        observation_schema,
        action_schema,
        int(action_width if action_width is not None else joint_count),
        joint_count=int(joint_count),
    )
    action_spans = parse_action_spans(fallback)
    action_width = validate_state_spans(action_spans) if action_spans else int(joint_count)
    return EmbodimentTask(action_width, parse_state_spans(fallback))


__all__ = [
    "DEFAULT_GENERIC_PARTS",
    "EmbodimentTask",
    "Task",
    "legacy_embodiment_config",
    "make_task",
    "map_action_row",
    "normalize_action_schema",
    "parse_action_spans",
    "parse_state_spans",
    "validate_state_spans",
]
