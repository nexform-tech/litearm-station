"""Task plugins: observation construction driven by body/model contracts.

Observations are built per *embodiment config* (the DreamLabs ``embodiment_config``
format: ``state`` / ``action`` part spans, ``video`` roles) or, for legacy
``station.yaml`` files, from the schema parts (``observation_schema`` /
``action_schema``).  Nothing here knows a specific task or robot.

``EmbodimentTask`` builds the flat state vector in the order of the embodiment
config's ``state`` spans.  ``GenericTask`` keeps the legacy part-schema path so
existing configs keep working.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..embodiment import EmbodimentDescription, resolve_embodiment
from .safety import SafetyError

OBS_DIM = 27
DEFAULT_GENERIC_PARTS = ("joint_pos", "joint_vel", "last_action")
DEFAULT_STATE_PARTS = ("joint_pos", "joint_vel", "ball_pos", "ball_vel", "last_action")

# State part names the core can resolve from (q, dq, last_action) without a driver.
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
        observations: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        raise NotImplementedError

    def accepts_ball(self) -> bool:
        return False

    def required_state_parts(self) -> set[str]:
        """State part names that must be supplied by a driver/observation provider."""
        return set()


class EmbodimentTask(Task):
    """Observation vector assembled from an embodiment config's state parts.

    Each part is resolved from the robot state (``arm_q``/``joint_pos``,
    ``arm_dq``/``joint_vel``, ``last_action``), the legacy ``ball_pos`` /
    ``ball_vel`` inputs, or the generic ``observations`` mapping provided by the
    driver plugin.  A missing part returns ``None`` so the control loop holds the
    safe pose instead of driving the policy with stale data.
    """

    name = "embodiment"

    def __init__(self, joint_count: int, state_spans: Sequence[tuple[str, int, int]]) -> None:
        self.joint_count = int(joint_count)
        self.state_spans = list(state_spans)
        self.width = validate_state_spans(self.state_spans)
        super().__init__(self.joint_count, self.width)

    @classmethod
    def from_config(cls, joint_count: int, config: Mapping[str, Any] | None) -> "EmbodimentTask":
        return cls(joint_count, parse_state_spans(config))

    def required_state_parts(self) -> set[str]:
        return {name for name, _, _ in self.state_spans if name not in _CORE_STATE_PARTS}

    def accepts_ball(self) -> bool:
        return any(name in ("ball_pos", "ball_vel") for name, _, _ in self.state_spans)

    def _value(
        self,
        name: str,
        width: int,
        *,
        q: np.ndarray,
        dq: np.ndarray,
        last_raw: np.ndarray,
        ball_pos: np.ndarray | None,
        ball_vel: np.ndarray | None,
        observations: Mapping[str, Any] | None,
    ) -> np.ndarray | None:
        source = _CORE_STATE_PARTS.get(name)
        if source == "q":
            value: Any = q
        elif source == "dq":
            value = dq
        elif source == "last_action":
            value = last_raw
        elif name == "ball_pos":
            value = observations.get(name) if observations and name in observations else ball_pos
        elif name == "ball_vel":
            value = observations.get(name) if observations and name in observations else ball_vel
        elif observations and name in observations:
            value = observations[name]
        else:
            return None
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
        *,
        q: np.ndarray,
        dq: np.ndarray,
        ready: np.ndarray,
        ready_center: np.ndarray,
        last_raw: np.ndarray,
        ball_pos: np.ndarray | None,
        ball_vel: np.ndarray | None,
        observations: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        dq_arr = np.asarray(dq, dtype=np.float64).reshape(-1)
        last = np.asarray(last_raw, dtype=np.float64).reshape(-1)
        if q_arr.shape != (self.joint_count,) or dq_arr.shape != (self.joint_count,):
            raise SafetyError(
                f"state has {q_arr.shape}/{dq_arr.shape}, expected ({self.joint_count},)"
            )
        segments: list[np.ndarray] = []
        for name, start, end in self.state_spans:
            width = end - start
            value = self._value(
                name,
                width,
                q=q_arr,
                dq=dq_arr,
                last_raw=last,
                ball_pos=ball_pos,
                ball_vel=ball_vel,
                observations=observations,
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


def _parts_from_schema(schema: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if schema is None:
        return [{"name": name} for name in DEFAULT_GENERIC_PARTS]
    if not isinstance(schema, Mapping):
        raise SafetyError("observation_schema must be a mapping")
    kind = schema.get("type")
    if kind == "bounce-27":  # legacy alias kept for old station.yaml files
        return [{"name": name} for name in DEFAULT_STATE_PARTS]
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
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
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
    """Legacy part-schema task (observation_schema parts, centered joints/ball)."""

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
        if self.observation_schema.get("type") == "bounce-27":
            self.centered = True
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
            "joint_pos": n,
            "joint_vel": n,
            "last_action": n,
            "ball_pos": 3,
            "ball_vel": 3,
        }.get(str(name), 0)

    def accepts_ball(self) -> bool:
        return any(p.get("name") in ("ball_pos", "ball_vel") for p in self.parts)

    def required_state_parts(self) -> set[str]:
        if self.accepts_ball():
            return {"ball_pos", "ball_vel"}
        return set()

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
        observations: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        dq_arr = np.asarray(dq, dtype=np.float64).reshape(-1)
        last = np.asarray(last_raw, dtype=np.float64).reshape(-1)
        if q_arr.shape != (self.joint_count,) or dq_arr.shape != (self.joint_count,):
            raise SafetyError(
                f"state has {q_arr.shape}/{dq_arr.shape}, expected ({self.joint_count},)"
            )
        if observations:
            if ball_pos is None and observations.get("ball_pos") is not None:
                ball_pos = np.asarray(observations["ball_pos"], dtype=np.float64).reshape(-1)
            if ball_vel is None and observations.get("ball_vel") is not None:
                ball_vel = np.asarray(observations["ball_vel"], dtype=np.float64).reshape(-1)
        segments: list[np.ndarray] = []
        for part in self.parts:
            name = str(part.get("name"))
            scale = float(part.get("scale", 1.0))
            if name == "joint_pos":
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


def default_embodiment_config(
    observation_schema: Mapping[str, Any] | None = None,
    action_schema: Mapping[str, Any] | None = None,
    joint_count: int = 7,
) -> dict[str, Any]:
    """Builds an ``embodiment_config`` from legacy station.yaml schema fields.

    Used as a fallback when the inference service/model record does not carry an
    ``embodiment_config`` yet.
    """
    n = int(joint_count)
    parts: list[str] = []
    centered = False
    if isinstance(observation_schema, Mapping):
        if observation_schema.get("type") == "bounce-27":
            parts = list(DEFAULT_STATE_PARTS)
            centered = True
        else:
            raw = observation_schema.get("parts")
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                for item in raw:
                    name = item.get("name") if isinstance(item, Mapping) else item
                    if isinstance(name, str) and name:
                        parts.append(name)
            centered = bool(observation_schema.get("center", False))
    if not parts:
        parts = ["joint_pos", "joint_vel", "last_action"]
    widths = {
        "joint_pos": n,
        "joint_vel": n,
        "arm_q": n,
        "arm_dq": n,
        "last_action": n,
        "ball_pos": 3,
        "ball_vel": 3,
    }
    state: dict[str, list[int]] = {}
    cursor = 0
    for name in parts:
        mapped = {
            "joint_pos": "arm_q",
            "joint_vel": "arm_dq",
            "arm_q": "arm_q",
            "arm_dq": "arm_dq",
        }.get(name, name)
        width = widths.get(name)
        if width is None:
            continue
        state[mapped] = [cursor, cursor + width]
        cursor += width
    action_name = "joint"
    if isinstance(action_schema, Mapping):
        keys = [
            str(k) for k in action_schema.keys() if k not in ("type", "dim", "parts")
        ]
        if keys:
            action_name = keys[0]
        elif isinstance(action_schema.get("parts"), Mapping):
            nested = [str(k) for k in action_schema["parts"].keys()]
            if nested:
                action_name = nested[0]
    action_width = n
    if isinstance(action_schema, Mapping):
        raw_width = action_schema.get(action_name)
        if isinstance(raw_width, int) and not isinstance(raw_width, bool) and raw_width > 0:
            action_width = raw_width
    return {
        "state": state,
        "action": {action_name: [0, action_width]},
        "video": {"top": "observation.images.top"},
    }


def make_task(
    embodiment_id: str | None,
    *,
    joint_count: int,
    ready: np.ndarray,
    ready_center: np.ndarray,
    observation_schema: Mapping[str, Any] | None = None,
    action_schema: Mapping[str, Any] | None = None,
    embodiment_config: Mapping[str, Any] | None = None,
) -> Task:
    config = embodiment_config
    if isinstance(config, Mapping) and parse_state_spans(config):
        spans = parse_state_spans(config)
        return EmbodimentTask(joint_count, spans)
    key = (embodiment_id or "").strip()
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
    config = default_embodiment_config(observation_schema, action_schema, joint_count)
    return EmbodimentTask(joint_count, parse_state_spans(config))


__all__ = [
    "DEFAULT_GENERIC_PARTS",
    "DEFAULT_STATE_PARTS",
    "EmbodimentTask",
    "GenericTask",
    "OBS_DIM",
    "Task",
    "default_embodiment_config",
    "make_task",
    "map_action_row",
    "normalize_action_schema",
    "parse_action_spans",
    "parse_state_spans",
    "validate_state_spans",
]
