"""Policy adapters and explicit action-space mapping for model switching (B12).

A Live View Start may name ``(checkpoint, action_space)``.  Before the control loop
starts driving, the selection is resolved against the station's embodiment:

* every adapter declares the embodiments and action spaces its model schema supports;
* ``action_space="joint"`` feeds normalized 7-DOF joint targets straight to the
  controller (the bounce policy is one such adapter);
* ``action_space="eef"`` is accepted **only** when an explicit EEF->joint mapper
  (IK or a model action-schema declaration) is registered for the embodiment.  When
  no mapper is declared the selection is refused instead of guessing.

``PolicyCompatibilityError`` is raised for every unsupported or ambiguous selection;
callers must enter the safe-stop state and report the error.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from ..policy_client import PolicyFatal

ACTION_SPACES = ("joint", "eef")
JOINT_ACTION_DIM = 7


class PolicyCompatibilityError(PolicyFatal):
    """The requested (checkpoint, action_space, embodiment) cannot be run safely."""


@dataclass(frozen=True)
class PolicySelection:
    """Model a viewer or caller selected for the next run."""

    checkpoint: str | None = None
    action_space: str | None = None

    @property
    def effective_action_space(self) -> str:
        return self.action_space or "joint"

    def normalized(self, default_checkpoint: str | None = None) -> "PolicySelection":
        checkpoint = (self.checkpoint or "").strip() or (default_checkpoint or "").strip() or None
        return PolicySelection(checkpoint=checkpoint, action_space=self.action_space)

    def as_tuple(self) -> tuple[str | None, str | None]:
        return (self.checkpoint, self.action_space)


def selection_from_any(selection: Any) -> PolicySelection | None:
    """Normalizes ``None``/``PolicySelection``/``LiveModelSelection``/mapping/tuple."""
    if selection is None:
        return None
    if isinstance(selection, PolicySelection):
        return selection
    if isinstance(selection, Mapping):
        checkpoint = selection.get("checkpoint")
        action_space = selection.get("action_space")
    elif isinstance(selection, (tuple, list)) and len(selection) == 2:
        checkpoint, action_space = selection
    else:
        checkpoint = getattr(selection, "checkpoint", None)
        action_space = getattr(selection, "action_space", None)
    return PolicySelection(checkpoint=checkpoint, action_space=action_space)


# mapper(raw_action, obs) -> normalized 7-DOF joint action
EefToJointMapper = Callable[[np.ndarray, np.ndarray], np.ndarray]


class MappedActionPolicy:
    """Applies an explicit EEF->joint mapper to the inner policy's raw action."""

    def __init__(self, inner: Any, mapper: EefToJointMapper, *, action_dim: int = JOINT_ACTION_DIM):
        self.inner = inner
        self.mapper = mapper
        self.action_dim = int(action_dim)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        raw = np.asarray(self.inner(obs), dtype=np.float64).reshape(-1)
        mapped = np.asarray(self.mapper(raw, obs), dtype=np.float64).reshape(-1)
        if mapped.shape != (self.action_dim,) or not np.isfinite(mapped).all():
            raise PolicyFatal(
                "eef->joint mapper returned an invalid joint action: "
                f"shape={mapped.shape}, expected ({self.action_dim},) finite"
            )
        return mapped

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()

    @property
    def stats(self) -> Any:
        return getattr(self.inner, "stats", None)

    @property
    def dream_client(self) -> Any:
        return getattr(self.inner, "dream_client", None)

    @property
    def checkpoint(self) -> str | None:
        return getattr(self.inner, "checkpoint", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class PolicyAdapter(Protocol):
    """A model adapter declared for one or more embodiments/action spaces."""

    name: str
    embodiments: tuple[str, ...]
    action_spaces: tuple[str, ...]

    def supports_embodiment(self, embodiment: str) -> bool: ...

    def open(
        self,
        selection: PolicySelection,
        *,
        cfg: Any,
        creds: Any,
        ready: np.ndarray,
        ready_center: np.ndarray,
        settings: Any = None,
        eef_mapper: EefToJointMapper | None = None,
    ) -> Any: ...


class BouncePolicyAdapter:
    """Bounce checkpoint adapter: embodiment ``litearm-pingpong``, ``joint`` actions."""

    name = "bounce"
    embodiments = ("litearm-pingpong", "")
    action_spaces = ("joint",)

    def supports_embodiment(self, embodiment: str) -> bool:
        return "*" in self.embodiments or (embodiment or "") in self.embodiments

    def open(
        self,
        selection: PolicySelection,
        *,
        cfg: Any,
        creds: Any,
        ready: np.ndarray,
        ready_center: np.ndarray,
        settings: Any = None,
        eef_mapper: EefToJointMapper | None = None,
    ) -> Any:
        if eef_mapper is not None:
            raise PolicyCompatibilityError("bounce policy schema is joint-space; eef mapping does not apply")
        checkpoint = (selection.checkpoint or cfg.policy.checkpoint or "").strip()
        if not checkpoint:
            raise PolicyCompatibilityError("no checkpoint selected and policy.checkpoint is empty")
        if settings is None:
            from ..config import build_policy_settings

            settings = build_policy_settings(cfg, creds)
        from ..policy_client import RemoteBouncePolicy

        settings_for_model = dataclasses.replace(settings, checkpoint=checkpoint)
        policy = RemoteBouncePolicy(settings_for_model, ready, ready_center)
        return policy.open()


@dataclass(frozen=True)
class ResolvedPolicy:
    adapter: Any
    selection: PolicySelection
    action_space: str
    eef_mapper: EefToJointMapper | None = None


class PolicyRegistry:
    """Maps ``(embodiment, action_space)`` to an adapter and optional explicit mapper."""

    def __init__(
        self,
        adapters: list[Any] | None = None,
        eef_mappers: Mapping[str, EefToJointMapper] | None = None,
    ) -> None:
        self._adapters: list[Any] = list(adapters or [])
        self._eef_mappers: dict[str, EefToJointMapper] = dict(eef_mappers or {})

    def register_adapter(self, adapter: Any) -> None:
        if not hasattr(adapter, "open") or not hasattr(adapter, "action_spaces"):
            raise TypeError("policy adapter must define open() and action_spaces")
        self._adapters.append(adapter)

    def register_eef_mapper(self, embodiment: str, mapper: EefToJointMapper) -> None:
        """Declares an explicit EEF->joint mapping (IK or model action schema)."""
        if not callable(mapper):
            raise TypeError("eef mapper must be callable: mapper(raw_action, obs) -> joint_action")
        self._eef_mappers[embodiment or ""] = mapper

    def _eef_mapper_for(self, embodiment: str) -> EefToJointMapper | None:
        return self._eef_mappers.get(embodiment or "") or self._eef_mappers.get("*")

    def resolve(self, selection: PolicySelection, embodiment: str) -> ResolvedPolicy:
        if selection.action_space is not None and selection.action_space not in ACTION_SPACES:
            raise PolicyCompatibilityError(
                f"invalid action_space {selection.action_space!r}: expected one of {ACTION_SPACES}"
            )
        space = selection.effective_action_space
        adapter = next(
            (
                candidate
                for candidate in self._adapters
                if candidate.supports_embodiment(embodiment)
                and space in tuple(candidate.action_spaces)
            ),
            None,
        )
        mapper = self._eef_mapper_for(embodiment) if space == "eef" else None
        if adapter is None:
            if space == "eef":
                if mapper is None:
                    raise PolicyCompatibilityError(
                        f"action_space 'eef' is not supported for embodiment {embodiment!r}: "
                        "no explicit EEF->joint mapping (IK or model action schema) is declared; "
                        "refusing to guess"
                    )
                raise PolicyCompatibilityError(
                    f"action_space 'eef' is not supported for embodiment {embodiment!r}: "
                    "no policy adapter declares an eef action schema"
                )
            raise PolicyCompatibilityError(
                f"no policy adapter supports embodiment {embodiment!r} action_space {space!r} "
                f"(checkpoint {selection.checkpoint!r})"
            )
        if space == "eef" and mapper is None:
            raise PolicyCompatibilityError(
                f"action_space 'eef' for embodiment {embodiment!r} needs an explicit "
                "EEF->joint mapping (IK or model action schema); refusing to guess"
            )
        return ResolvedPolicy(adapter=adapter, selection=selection, action_space=space, eef_mapper=mapper)



class GenericJointPolicyAdapter:
    """Joint-space model adapter for non-LiteArm embodiments (e.g. SO-101, B14)."""

    name = "generic-joint"
    action_spaces = ("joint",)

    def __init__(self, embodiments: tuple[str, ...] = ("so101",)) -> None:
        self.embodiments = tuple(embodiments)

    def supports_embodiment(self, embodiment: str) -> bool:
        return "*" in self.embodiments or (embodiment or "") in self.embodiments

    def open(
        self,
        selection: PolicySelection,
        *,
        cfg: Any,
        creds: Any,
        ready: np.ndarray,
        ready_center: np.ndarray,
        settings: Any = None,
        eef_mapper: EefToJointMapper | None = None,
    ) -> Any:
        if eef_mapper is not None:
            raise PolicyCompatibilityError("generic joint policy is joint-space; eef mapping does not apply")
        checkpoint = (selection.checkpoint or cfg.policy.checkpoint or "").strip()
        if not checkpoint:
            raise PolicyCompatibilityError("no checkpoint selected and policy.checkpoint is empty")
        if settings is None:
            from ..config import build_policy_settings

            settings = build_policy_settings(cfg, creds)
        from ..policy_client import RemoteActionPolicy

        settings_for_model = dataclasses.replace(settings, checkpoint=checkpoint)
        schema = getattr(cfg.policy, "observation_schema", None) or {}
        raw_parts = schema.get("parts") if isinstance(schema, Mapping) else None
        parts: list[str] = []
        if isinstance(raw_parts, list):
            for item in raw_parts:
                name = item.get("name") if isinstance(item, Mapping) else item
                if isinstance(name, str) and name:
                    parts.append(name)
        action_key = "action.joint"
        action_schema = getattr(cfg.policy, "action_schema", None)
        if isinstance(action_schema, Mapping):
            keys = [k for k in action_schema.keys() if k not in ("type", "dim")]
            if len(keys) == 1:
                action_key = f"action.{keys[0]}"
        policy = RemoteActionPolicy(
            settings_for_model,
            ready,
            ready_center,
            action_key=action_key,
            parts=parts or None,
            centered=bool(schema.get("center", False)) if isinstance(schema, Mapping) else False,
            action_hz=cfg.policy.action_hz,
        )
        return policy.open()


def default_policy_registry() -> PolicyRegistry:
    return PolicyRegistry([BouncePolicyAdapter(), GenericJointPolicyAdapter()])


def open_policy_from_registry(
    registry: PolicyRegistry,
    selection: PolicySelection,
    *,
    cfg: Any,
    creds: Any,
    ready: np.ndarray,
    ready_center: np.ndarray,
    settings: Any = None,
) -> Any:
    """Resolves the selection (schema check) and opens the matching policy."""
    resolved = registry.resolve(selection, cfg.robot.embodiment)
    policy = resolved.adapter.open(
        resolved.selection,
        cfg=cfg,
        creds=creds,
        ready=ready,
        ready_center=ready_center,
        settings=settings,
        eef_mapper=resolved.eef_mapper,
    )
    if resolved.eef_mapper is not None:
        return MappedActionPolicy(policy, resolved.eef_mapper)
    return policy


__all__ = [
    "ACTION_SPACES",
    "BouncePolicyAdapter",
    "EefToJointMapper",
    "GenericJointPolicyAdapter",
    "JOINT_ACTION_DIM",
    "MappedActionPolicy",
    "PolicyAdapter",
    "PolicyCompatibilityError",
    "PolicyRegistry",
    "PolicySelection",
    "ResolvedPolicy",
    "default_policy_registry",
    "open_policy_from_registry",
    "selection_from_any",
]
