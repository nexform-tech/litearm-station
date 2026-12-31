"""Action semantics transform between a model contract and station actuators.

Maps contract action part columns onto actuator order (by part name/kind or
explicit mapping), then applies per-part affine/clip, delta or velocity
integration and gripper conventions.  Output is validated (finite, exact
actuator width); limits remain enforced by the controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .safety import SafetyError
from .tasks import parse_action_spans, validate_state_spans


class ActionTransformError(ValueError):
    """Action rows cannot be mapped/transformed safely."""


@dataclass
class _Part:
    name: str
    start: int
    end: int
    width: int
    indices: np.ndarray
    kind: str
    mode: str
    scale: float
    offset: float
    clip: tuple[float, float] | None
    convention: str
    binarize: bool
    threshold: float
    invert: bool
    has_affine: bool


def contract_part_metadata(config: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Optional DreamLabs-style ``embodiment_config.parts`` metadata."""
    if not isinstance(config, Mapping):
        return {}
    raw = config.get("parts")
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(name): dict(value)
        for name, value in raw.items()
        if isinstance(value, Mapping)
    }


def _infer_kind(name: str, meta: Mapping[str, Any]) -> str:
    kind = meta.get("kind")
    if isinstance(kind, str) and kind:
        lowered = kind.lower()
        if "grip" in lowered:
            return "gripper"
        if "arm" in lowered or "joint" in lowered:
            return "joint"
    lowered = name.lower()
    if "grip" in lowered:
        return "gripper"
    if any(tok in lowered for tok in ("joint", "arm", "pos", "position", "vel", "q", "dq")):
        return "joint"
    return "unknown"


def _default_config(contract_cfg: Mapping[str, Any] | None) -> tuple[str, dict[str, dict[str, Any]]]:
    if not isinstance(contract_cfg, Mapping):
        return "auto", {}
    mode = contract_cfg.get("mode", "auto")
    if mode not in ("auto", "passthrough"):
        raise ActionTransformError(f"unknown action_transform mode {mode!r}")
    parts = contract_cfg.get("parts")
    if parts is None:
        return str(mode), {}
    if not isinstance(parts, Mapping):
        raise ActionTransformError("action_transform.parts must be a mapping")
    return str(mode), {str(k): dict(v) for k, v in parts.items() if isinstance(v, Mapping)}


class ActionTransform:
    """Maps and transforms model action chunks into actuator-space target chunks."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        action_parts: Sequence[tuple[str, int]] | None = None,
        actuation_spec: Sequence[Any] | None = None,
        contract_parts: Mapping[str, Mapping[str, Any]] | None = None,
        action_hz: float = 20.0,
        action_space: str = "joint",
        ready: Any = None,
    ) -> None:
        self.action_space = str(action_space or "joint")
        self.action_hz = float(action_hz) if action_hz and action_hz > 0 else 20.0
        self.actuation = tuple(actuation_spec or ())
        self.actuator_names = [str(getattr(a, "name", f"actuator{i}")) for i, a in enumerate(self.actuation)]
        self.actuator_kinds = [str(getattr(a, "kind", "joint")) for a in self.actuation]
        self.action_parts = list(action_parts or ())
        self.parts: list[_Part] = []
        self.mode, self.part_cfg = _default_config(config)
        self.contract_meta = {str(k): dict(v) for k, v in (contract_parts or {}).items()}
        self._raw_width = sum(int(w) for _, w in self.action_parts) if self.action_parts else 0
        self._prev = (
            np.asarray(ready, dtype=np.float64).reshape(-1).copy()
            if ready is not None
            else np.zeros(len(self.actuation), dtype=np.float64)
        )
        if self._prev.shape != (len(self.actuation),):
            self._prev = np.zeros(len(self.actuation), dtype=np.float64)
        if self.action_space != "eef" and self.mode != "passthrough":
            self._build_parts()
        elif self.action_space != "eef" and self.mode == "passthrough":
            if self.action_parts and len(self.actuation):
                width = sum(w for _, w in self.action_parts)
                if width != len(self.actuation):
                    raise ActionTransformError(
                        f"action_transform passthrough width {width} does not match actuator count "
                        f"{len(self.actuation)}"
                    )

    @property
    def raw_width(self) -> int:
        return self._raw_width

    def reset(self, prev: Any = None) -> None:
        if prev is not None:
            arr = np.asarray(prev, dtype=np.float64).reshape(-1)
            if arr.shape == (len(self.actuation),):
                self._prev = arr.copy()
        else:
            self._prev = np.zeros(len(self.actuation), dtype=np.float64)

    def set_previous(self, row: Any) -> None:
        arr = np.asarray(row, dtype=np.float64).reshape(-1)
        if arr.shape == (len(self.actuation),) and np.isfinite(arr).all():
            self._prev = arr.copy()

    # -- mapping -------------------------------------------------------------------

    def _config_for(self, name: str, meta: Mapping[str, Any]) -> dict[str, Any]:
        if name in self.part_cfg:
            return dict(self.part_cfg[name])
        kind = _infer_kind(name, meta)
        candidates = [
            (key, value)
            for key, value in self.part_cfg.items()
            if key not in {n for n, _ in self.action_parts}
            and (
                value.get("kind") == kind
                or _infer_kind(key, value) == kind
            )
        ]
        if len(candidates) == 1:
            return dict(candidates[0][1])
        return {}

    def _indices_for(self, name: str, width: int, meta: Mapping[str, Any], cfg: Mapping[str, Any]) -> np.ndarray:
        explicit = cfg.get("actuators", cfg.get("actuator"))
        if isinstance(explicit, str):
            explicit = [explicit]
        if isinstance(explicit, (list, tuple)):
            names = [str(v) for v in explicit]
            try:
                idx = [self.actuator_names.index(n) for n in names]
            except ValueError as exc:
                raise ActionTransformError(
                    f"action part {name!r} maps to unknown actuator(s) {names}; known: {self.actuator_names}"
                ) from exc
            if len(idx) != width:
                raise ActionTransformError(
                    f"action part {name!r} width {width} does not match mapped actuator(s) {names}"
                )
            return np.asarray(idx, dtype=int)
        # Exact actuator name match for a single-column part.
        if width == 1 and name in self.actuator_names:
            return np.asarray([self.actuator_names.index(name)], dtype=int)
        kind = _infer_kind(name, {**meta, **cfg})
        if kind == "gripper":
            grippers = [
                i for i, k in enumerate(self.actuator_kinds)
                if k == "gripper" or "grip" in self.actuator_names[i].lower()
            ]
            if len(grippers) == 1 and width == 1:
                return np.asarray(grippers, dtype=int)
            raise ActionTransformError(
                f"cannot map gripper action part {name!r} (width {width}) to actuators {self.actuator_names}"
            )
        if kind == "joint":
            joints = [i for i, k in enumerate(self.actuator_kinds) if k == "joint"]
            if width == len(joints) and joints:
                return np.asarray(joints, dtype=int)
            # One joint-wide part (name like arm_q with suffix) or per-joint exact names.
            if width == 1 and self.actuator_names:
                for i, an in enumerate(self.actuator_names):
                    if an.lower() in name.lower():
                        return np.asarray([i], dtype=int)
            raise ActionTransformError(
                f"joint action part {name!r} width {width} does not match joint actuators "
                f"{[self.actuator_names[i] for i in joints]}"
            )
        raise ActionTransformError(
            f"cannot map action part {name!r} to station actuators {self.actuator_names}; "
            "declare policy.action_transform.parts.<part>.actuator"
        )

    def _build_parts(self) -> None:
        if not self.action_parts:
            raise ActionTransformError("action_transform needs contract action parts")
        if not self.actuation:
            raise ActionTransformError("action_transform needs actuator specification")
        raw_width = sum(w for _, w in self.action_parts)
        cursor = 0
        covered: list[int] = []
        for name, width in self.action_parts:
            meta = {**self.contract_meta.get(name, {})}
            cfg = self._config_for(name, meta)
            indices = self._indices_for(name, width, meta, cfg)
            if len(indices) != width:
                raise ActionTransformError(
                    f"action part {name!r} width {width} mapped to {len(indices)} actuators"
                )
            kind = "joint"
            inferred_kind = _infer_kind(name, meta)
            if "kind" in cfg:
                kind = "gripper" if "grip" in str(cfg["kind"]).lower() else "joint"
            elif inferred_kind in ("joint", "gripper"):
                kind = inferred_kind
            elif any(self.actuator_kinds[i] == "gripper" for i in indices) and all(
                self.actuator_kinds[i] == "gripper" for i in indices
            ):
                kind = "gripper"
            else:
                kind = "joint"
            mode = str(cfg.get("mode") or ("delta" if meta.get("delta") is True else "absolute"))
            if meta.get("actions") == "delta" and "mode" not in cfg and meta.get("delta") is not True:
                mode = "delta"
            if mode not in ("absolute", "delta", "velocity"):
                raise ActionTransformError(f"unknown transform mode {mode!r} for action part {name!r}")
            has_affine = "scale" in cfg or "offset" in cfg or "clip" in cfg
            scale = float(cfg.get("scale", 1.0))
            offset = float(cfg.get("offset", 0.0))
            clip = cfg.get("clip")
            if clip is not None:
                clip = (float(clip[0]), float(clip[1]))
            convention = str(cfg.get("convention", "raw"))
            if convention not in ("closed0_open1", "normalized", "raw"):
                raise ActionTransformError(f"unknown gripper convention {convention!r} for action part {name!r}")
            binarize = bool(cfg.get("binarize", False))
            threshold = float(cfg.get("threshold", 0.5))
            invert = bool(cfg.get("invert", False))
            self.parts.append(
                _Part(
                    name=name,
                    start=cursor,
                    end=cursor + width,
                    width=width,
                    indices=indices,
                    kind=kind,
                    mode=mode,
                    scale=scale,
                    offset=offset,
                    clip=clip,
                    convention=convention,
                    binarize=binarize,
                    threshold=threshold,
                    invert=invert,
                    has_affine=has_affine,
                )
            )
            covered.extend(int(i) for i in indices)
            cursor += width
        if sorted(covered) != list(range(len(self.actuation))):
            missing = [self.actuator_names[i] for i in range(len(self.actuation)) if i not in covered]
            extra = sorted({i for i in covered if covered.count(i) > 1})
            raise ActionTransformError(
                f"action parts do not cover actuators exactly once (missing={missing}, duplicate={extra})"
            )
        if raw_width != cursor:
            raise ActionTransformError("action part spans are inconsistent")

    # -- transform -----------------------------------------------------------------

    def _apply_part(self, part: _Part, raw: np.ndarray, prev: np.ndarray, dt: float) -> np.ndarray:
        y = np.asarray(raw, dtype=np.float64).reshape(-1).copy()
        do_gripper = part.kind == "gripper" and (
            part.convention != "raw" or part.invert or part.binarize
        )
        if do_gripper:
            if part.convention in ("closed0_open1", "normalized"):
                if part.invert:
                    y = 1.0 - y
                if part.binarize:
                    y = (y >= part.threshold).astype(np.float64)
                if part.has_affine:
                    y = y * part.scale + part.offset
                else:
                    lows = np.asarray(
                        [float(getattr(self.actuation[int(i)], "lower", 0.0)) for i in part.indices],
                        dtype=np.float64,
                    )
                    highs = np.asarray(
                        [float(getattr(self.actuation[int(i)], "upper", 1.0)) for i in part.indices],
                        dtype=np.float64,
                    )
                    y = lows + y * (highs - lows)
            else:
                if part.invert:
                    y = -y
                if part.binarize:
                    y = (y >= part.threshold).astype(np.float64)
                y = y * part.scale + part.offset
        else:
            y = y * part.scale + part.offset
        if part.clip is not None:
            y = np.clip(y, part.clip[0], part.clip[1])
        if part.mode == "absolute":
            target = y
        elif part.mode == "delta":
            target = prev[part.indices] + y
        else:  # velocity
            target = prev[part.indices] + y * dt
        return target

    def transform_chunk(
        self,
        rows: np.ndarray,
        *,
        prev_target: Any = None,
        dt: float | None = None,
        now: float | None = None,
    ) -> np.ndarray:
        arr = np.asarray(rows, dtype=np.float64)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ActionTransformError(f"action chunk has invalid shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ActionTransformError("action chunk contains non-finite values")
        if self.action_space == "eef":
            if self._raw_width and arr.shape[1] != self._raw_width:
                raise ActionTransformError(
                    f"eef action width {arr.shape[1]} does not match contract action width {self._raw_width}"
                )
            return arr[0].copy() if squeeze else arr.copy()
        if self.mode == "passthrough":
            if arr.shape[1] != len(self.actuation):
                raise ActionTransformError(
                    f"action width {arr.shape[1]} does not match actuator count {len(self.actuation)}"
                )
            return arr[0].copy() if squeeze else arr.copy()
        if arr.shape[1] != self._raw_width:
            raise ActionTransformError(
                f"action width {arr.shape[1]} does not match contract action width {self._raw_width}"
            )
        prev = self._prev.copy()
        if prev_target is not None:
            candidate = np.asarray(prev_target, dtype=np.float64).reshape(-1)
            if candidate.shape == prev.shape and np.isfinite(candidate).all():
                prev = candidate.copy()
        dt_step = float(dt) if dt is not None and dt > 0 else 1.0 / self.action_hz
        out = np.zeros((arr.shape[0], len(self.actuation)), dtype=np.float64)
        for row_idx, row in enumerate(arr):
            target = np.zeros(len(self.actuation), dtype=np.float64)
            for part in self.parts:
                target[part.indices] = self._apply_part(part, row[part.start:part.end], prev, dt_step)
            if not np.isfinite(target).all():
                raise ActionTransformError("action transform produced non-finite values")
            out[row_idx] = target
            prev = target
        self._prev = out[-1].copy()
        return out[0].copy() if squeeze else out


def check_action_part_mapping(
    config: Mapping[str, Any] | None,
    actuation_spec: Sequence[Any] | None,
    action_transform: Mapping[str, Any] | None = None,
) -> list[str]:
    """Returns preflight errors for action part -> actuator mapping."""
    if not isinstance(config, Mapping) or not actuation_spec:
        return []
    try:
        spans = parse_action_spans(config)
    except SafetyError:
        return []
    if not spans:
        return []
    parts = [(name, end - start) for name, start, end in spans]
    try:
        ActionTransform(
            action_transform,
            action_parts=parts,
            actuation_spec=actuation_spec,
            contract_parts=contract_part_metadata(config),
        )
    except (ActionTransformError, SafetyError, ValueError) as exc:
        return [str(exc)]
    return []


__all__ = [
    "ActionTransform",
    "ActionTransformError",
    "check_action_part_mapping",
    "contract_part_metadata",
]
