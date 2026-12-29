"""Action adapters: contract-space model actions -> actuator target vectors.

An action adapter translates a model's contract action row into an absolute
target vector in ``ActuatorSpec`` order.  It never performs safety clamping:
the core control loop always owns hard actuator limits, rate limiting and the
action-chunk starvation policy.

The built-in ``absolute_actuation`` adapter passes DreamLabs/general-VLA action
vectors through unchanged (equal width to the actuator spec).  Task/embodiment
specific semantics (normalization, EMA windows, offsets) live in separately
installed plugins registered in ``litearm_station.action_adapters``.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

ENTRY_POINT_GROUP = "litearm_station.action_adapters"


class ActionAdapterError(Exception):
    """Action adapter cannot translate this action/configuration."""


class ActionPluginError(ActionAdapterError):
    """Action adapter plugin could not be found, loaded, or instantiated."""


@runtime_checkable
class ActionAdapter(Protocol):
    name: str
    embodiments: tuple[str, ...]
    action_spaces: tuple[str, ...]

    def configure(
        self,
        *,
        model: Any,
        actuation: Sequence[Any],
        config: Mapping[str, Any],
    ) -> None: ...

    def to_target(
        self,
        contract_action: np.ndarray,
        *,
        obs: Mapping[str, Any],
        now: float,
    ) -> np.ndarray: ...

    def observation_parts(
        self, *, obs_contract: Mapping[str, Any], now: float
    ) -> dict[str, np.ndarray]: ...

    def reset(self) -> None: ...


class BaseActionAdapter:
    name = "base"
    embodiments: tuple[str, ...] = ("*",)
    action_spaces: tuple[str, ...] = ("joint",)

    def __init__(self) -> None:
        self.actuation: tuple[Any, ...] = ()
        self.config: dict[str, Any] = {}
        self.model: Any = None

    def supports_model(self, contract: Mapping[str, Any] | None) -> bool:
        """Optional model-level filter (default: no restriction)."""
        return True

    def configure(
        self, *, model: Any, actuation: Sequence[Any], config: Mapping[str, Any]
    ) -> None:
        self.model = model
        self.actuation = tuple(actuation or ())
        self.config = dict(config or {})
        if not self.actuation:
            raise ActionAdapterError(
                f"action adapter {self.name!r} needs at least one actuator"
            )

    def to_target(
        self, contract_action: np.ndarray, *, obs: Mapping[str, Any], now: float
    ) -> np.ndarray:
        raise NotImplementedError

    def observation_parts(
        self, *, obs_contract: Mapping[str, Any], now: float
    ) -> dict[str, np.ndarray]:
        return {}

    def reset(self) -> None:
        return None


class AbsoluteActuationAdapter(BaseActionAdapter):
    """Built-in universal adapter: contract action == absolute actuator target."""

    name = "absolute_actuation"
    embodiments = ("*",)
    action_spaces = ("joint", "absolute")

    @property
    def action_dim(self) -> int:
        return len(self.actuation)

    def to_target(
        self, contract_action: np.ndarray, *, obs: Mapping[str, Any], now: float
    ) -> np.ndarray:
        arr = np.asarray(contract_action, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        arr = arr.reshape(-1)
        if not self.actuation:
            raise ActionAdapterError("absolute_actuation is not configured")
        if arr.shape != (len(self.actuation),):
            raise ActionAdapterError(
                f"action width {arr.size} does not match actuator count {len(self.actuation)}"
            )
        if not np.isfinite(arr).all():
            raise ActionAdapterError("contract action contains non-finite values")
        return arr.copy()


@dataclass
class ActionPluginContext:
    plugin: str
    config: Mapping[str, Any] = field(default_factory=dict)
    cfg: Any = None
    options: Mapping[str, Any] = field(default_factory=dict)

    def option(self, name: str, default: Any = None) -> Any:
        return self.config.get(name, default)


# -- plugin loading ------------------------------------------------------------


def action_entry_points(group: str = ENTRY_POINT_GROUP) -> list[Any]:
    eps = importlib_metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=group))
    return list(eps.get(group, ()))  # pragma: no cover


def discover_action_plugins(group: str = ENTRY_POINT_GROUP) -> dict[str, str]:
    found: dict[str, str] = {}
    for ep in action_entry_points(group):
        name = getattr(ep, "name", None)
        if not isinstance(name, str) or not name or name in found:
            continue
        found[name] = f"entry-point:{getattr(ep, 'value', '?')}"
    return found


def load_action_plugin_factory(
    name: str, group: str = ENTRY_POINT_GROUP
) -> Callable[[ActionPluginContext], ActionAdapter]:
    entry_point = None
    for ep in action_entry_points(group):
        if getattr(ep, "name", None) == name:
            entry_point = ep
            break
    if entry_point is None:
        available = ", ".join(sorted(discover_action_plugins(group))) or "none"
        raise ActionPluginError(
            f"unknown action adapter plugin {name!r}; available plugins: {available}"
        )
    try:
        loaded = entry_point.load()
    except ImportError as exc:
        raise ActionPluginError(
            f"action adapter plugin {name!r} is missing a dependency: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ActionPluginError(
            f"failed to load action adapter plugin {name!r}: {exc}"
        ) from exc
    if not callable(loaded):
        raise ActionPluginError(
            f"action adapter plugin {name!r} entry point is not callable: {loaded!r}"
        )
    return loaded


def _instantiate_adapter(plugin: str, factory: Any, ctx: ActionPluginContext) -> ActionAdapter:
    try:
        adapter = factory(ctx)
    except ActionPluginError:
        raise
    except ImportError as exc:
        raise ActionPluginError(
            f"action adapter plugin {plugin!r} is missing a dependency: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ActionPluginError(
            f"action adapter plugin {plugin!r} failed to create adapter: {exc}"
        ) from exc
    for attr in ("to_target", "configure"):
        if not callable(getattr(adapter, attr, None)):
            raise ActionPluginError(
                f"action adapter plugin {plugin!r} returned an invalid adapter: missing {attr}()"
            )
    return adapter


def _supports(
    adapter: Any,
    *,
    embodiment: str,
    action_space: str,
    contract: Mapping[str, Any] | None = None,
) -> bool:
    embodiments = tuple(getattr(adapter, "embodiments", ("*",)) or ())
    spaces = tuple(getattr(adapter, "action_spaces", ("joint",)) or ())
    if not ("*" in embodiments or embodiment in embodiments):
        return False
    if not ("*" in spaces or action_space in spaces):
        return False
    checker = getattr(adapter, "supports_model", None)
    if callable(checker):
        try:
            if not checker(contract):
                return False
        except Exception:  # noqa: BLE001 - a broken checker must not be selected
            return False
    return True


class ActionAdapterRegistry:
    """Selects an action adapter for ``(embodiment, action_space, contract)``."""

    def __init__(self, adapters: Sequence[Any] | None = None) -> None:
        self._adapters: list[Any] = list(adapters) if adapters is not None else [AbsoluteActuationAdapter()]
        if adapters is None:
            try:
                self._discover_plugins_best_effort()
            except Exception:  # noqa: BLE001
                pass

    def register(self, adapter: Any) -> None:
        if not callable(getattr(adapter, "to_target", None)):
            raise TypeError("action adapter must define to_target()")
        self._adapters.append(adapter)

    def _discover_plugins_best_effort(self) -> list[str]:
        return self.discover_plugins()

    def discover_plugins(self) -> list[str]:
        """Instantiates installed entry-point adapter factories with empty config."""
        names: list[str] = []
        existing = {
            (getattr(a, "name", ""), getattr(a, "plugin_name", "")) for a in self._adapters
        }
        seen_factories: set[int] = set()
        for name in sorted(discover_action_plugins()):
            try:
                factory = load_action_plugin_factory(name)
                if id(factory) in seen_factories:
                    if not any(name in pair for pair in existing):
                        names.append(name)
                    continue
                seen_factories.add(id(factory))
                adapter = _instantiate_adapter(name, factory, ActionPluginContext(plugin=name))
                if any(
                    getattr(a, "name", "") == getattr(adapter, "name", "")
                    for a in self._adapters
                ):
                    continue
                self.register(adapter)
                names.append(name)
            except ActionAdapterError:
                continue
        return names

    def select(
        self,
        *,
        embodiment: str,
        action_space: str,
        contract: Mapping[str, Any] | None = None,
    ) -> Any | None:
        best: tuple[int, Any] | None = None
        for index, adapter in enumerate(self._adapters):
            if not _supports(
                adapter, embodiment=embodiment, action_space=action_space, contract=contract
            ):
                continue
            embodiments = tuple(getattr(adapter, "embodiments", ("*",)) or ())
            spaces = tuple(getattr(adapter, "action_spaces", ("*",)) or ())
            score = 0
            if embodiment in embodiments:
                score += 2
            if action_space in spaces:
                score += 1
            if not isinstance(adapter, AbsoluteActuationAdapter):
                score += 1
            if best is None or score > best[0]:
                best = (score, adapter)
        return None if best is None else best[1]

    def resolve(
        self,
        embodiment: str,
        action_space: str,
        *,
        contract: Mapping[str, Any] | None = None,
        model: Any = None,
        actuation: Sequence[Any] = (),
        config: Mapping[str, Any] | None = None,
        name: str | None = None,
    ) -> ActionAdapter:
        adapter: Any
        if name:
            adapter = self._by_name(name)
        else:
            adapter = self.select(
                embodiment=embodiment, action_space=action_space, contract=contract
            )
            if adapter is None:
                installed = ", ".join(sorted(discover_action_plugins())) or "none"
                raise ActionPluginError(
                    f"no action adapter supports embodiment {embodiment!r} action_space "
                    f"{action_space!r} (installed plugin adapters: {installed})"
                )
        try:
            adapter.configure(
                model=model if model is not None else (contract or {}),
                actuation=tuple(actuation),
                config=dict(config or {}),
            )
        except ActionAdapterError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ActionAdapterError(
                f"action adapter {getattr(adapter, 'name', type(adapter).__name__)!r} "
                f"configure failed: {exc}"
            ) from exc
        return adapter

    def _by_name(self, name: str) -> Any:
        if name in ("absolute_actuation", "absolute"):
            for adapter in self._adapters:
                if getattr(adapter, "name", "") == "absolute_actuation":
                    return adapter
            adapter = AbsoluteActuationAdapter()
            self._adapters.append(adapter)
            return adapter
        for adapter in self._adapters:
            if getattr(adapter, "name", "") == name or getattr(adapter, "plugin_name", "") == name:
                return adapter
        factory = load_action_plugin_factory(name)
        adapter = _instantiate_adapter(name, factory, ActionPluginContext(plugin=name))
        self._adapters.append(adapter)
        return adapter


def default_action_adapter_registry() -> ActionAdapterRegistry:
    return ActionAdapterRegistry()


def _legacy_pingpong_config(cfg: Any, adapter_name: str) -> dict[str, Any]:
    """Builds equivalent adapter config from deprecated ``station.*`` fields."""
    out: dict[str, Any] = {}
    if cfg is None:
        return out
    st = getattr(cfg, "station", None)
    if st is None:
        return out
    if getattr(st, "bounce_span", None) is not None:
        out["span"] = list(st.bounce_span)
    if getattr(st, "ready_center", None) is not None:
        out["ready_center"] = list(st.ready_center)
    if getattr(st, "action_scale", None) is not None:
        out["action_scale"] = float(st.action_scale)
    if getattr(st, "ema_alpha", None) is not None:
        out["ema_alpha"] = float(st.ema_alpha)
    if getattr(st, "max_speed", None) is not None:
        out.setdefault("max_speed", float(st.max_speed))
    if getattr(st, "control_hz", None) is not None:
        out.setdefault("control_hz", float(st.control_hz))
    return out


def resolve_action_adapter(
    *,
    cfg: Any,
    contract: Mapping[str, Any] | None,
    embodiment: str,
    action_space: str,
    actuation: Sequence[Any],
    model: Any = None,
    registry: ActionAdapterRegistry | None = None,
    ready: Sequence[float] | np.ndarray | None = None,
    adapter_name: str | None = None,
) -> ActionAdapter:
    """Resolves and configures the action adapter for one model/embodiment."""
    reg = registry or default_action_adapter_registry()
    name = (adapter_name or getattr(getattr(cfg, "policy", None), "action_adapter", "") or "").strip() or None
    if name is None:
        # Auto discovery: plugins were registered by default registry.
        try:
            pass
        except Exception:  # pragma: no cover
            pass
    adapter_config: dict[str, Any] = {}
    if cfg is not None:
        entries = getattr(cfg, "actions", {}) or {}
        for entry_name, entry in entries.items():
            if not getattr(entry, "enabled", True):
                continue
            if name is None or entry_name == name:
                adapter_config.update(dict(getattr(entry, "config", {}) or {}))
        adapter_config.update(dict(getattr(getattr(cfg, "policy", None), "action_adapter_config", {}) or {}))
        # Legacy station.* fields migrate to the pingpong-style plugin config.
        legacy = _legacy_pingpong_config(cfg, name or "")
        if legacy and (name is None or "pingpong" in name or "pingpong" in (
            getattr(_reg_select_name(reg, embodiment, action_space, contract), "name", "")
        )):
            for key, value in legacy.items():
                adapter_config.setdefault(key, value)
        if ready is not None:
            adapter_config.setdefault("ready", [float(v) for v in np.asarray(ready).reshape(-1)])
        _, arm = cfg.primary_arm() if hasattr(cfg, "primary_arm") else (None, None)
        if arm is not None:
            adapter_config.setdefault("home", list(arm.home))
    if ready is not None:
        adapter_config.setdefault("ready", [float(v) for v in np.asarray(ready).reshape(-1)])
    return reg.resolve(
        embodiment,
        action_space,
        contract=contract,
        model=model,
        actuation=actuation,
        config=adapter_config,
        name=name,
    )


def _reg_select_name(reg: ActionAdapterRegistry, embodiment, action_space, contract):
    try:
        return reg.select(embodiment=embodiment, action_space=action_space, contract=contract)
    except Exception:  # noqa: BLE001
        return None


ABSOLUTE_ACTUATION = "absolute_actuation"


def absolute_actuation() -> AbsoluteActuationAdapter:
    """Factory for the built-in absolute actuation adapter."""
    return AbsoluteActuationAdapter()


__all__ = [
    "ABSOLUTE_ACTUATION",
    "AbsoluteActuationAdapter",
    "absolute_actuation",
    "ActionAdapter",
    "ActionAdapterError",
    "ActionAdapterRegistry",
    "ActionPluginContext",
    "ActionPluginError",
    "BaseActionAdapter",
    "ENTRY_POINT_GROUP",
    "action_entry_points",
    "default_action_adapter_registry",
    "discover_action_plugins",
    "load_action_plugin_factory",
    "resolve_action_adapter",
]
