"""Observation providers and the core observation pipeline.

The core control loop only knows state *part names* and their widths from a
model's ``embodiment_config``.  Body parts (joint positions/velocities, named
actuators, last action) are resolved by the core; every other part (e.g. a
tracked object) comes from an installed observation-provider plugin registered
in the ``litearm_station.observations`` entry point group.

A provider's value is an :class:`ObservationSample`; missing, invalid or stale
(``age_s > max_age_s``) samples make the whole observation unavailable and the
control loop holds the safe pose instead of driving the model with stale data.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

ENTRY_POINT_GROUP = "litearm_station.observations"

# State part names the core resolves from the current actuator state.
CORE_STATE_PARTS = (
    "arm_q",
    "joint_pos",
    "arm_dq",
    "joint_vel",
    "last_action",
)


class ObservationPluginError(Exception):
    """Observation provider plugin could not be loaded, opened, or configured."""


class ObservationUnavailable(Exception):
    """One or more required state parts are missing, invalid or stale."""

    def __init__(self, missing: Sequence[str], reasons: Mapping[str, str] | None = None) -> None:
        self.missing = sorted(str(name) for name in missing)
        self.reasons = dict(reasons or {})
        detail = ", ".join(
            f"{name}({self.reasons[name]})" if name in self.reasons else name
            for name in self.missing
        )
        super().__init__(f"observation unavailable: {detail}")


@dataclass(frozen=True)
class ObservationSample:
    value: np.ndarray
    timestamp: float
    age_s: float
    valid: bool = True

    def __post_init__(self) -> None:
        value = np.asarray(self.value, dtype=np.float64).reshape(-1)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "timestamp", float(self.timestamp))
        object.__setattr__(self, "age_s", float(self.age_s))


@dataclass
class ObservationContext:
    """Everything an observation provider factory/plugin gets on ``open()``."""

    plugin: str = ""
    config: Mapping[str, Any] = field(default_factory=dict)
    driver: Any = None
    cameras: Any = None
    cfg: Any = None
    clock: Callable[[], float] = time.monotonic
    auto: bool = False

    def now(self) -> float:
        return float(self.clock())

    def option(self, name: str, default: Any = None) -> Any:
        return self.config.get(name, default)


@runtime_checkable
class ObservationProvider(Protocol):
    name: str

    def open(self, ctx: ObservationContext) -> None: ...
    def close(self) -> None: ...
    def provides(self) -> Mapping[str, int]: ...
    def read(self, parts: set[str], *, now: float) -> dict[str, ObservationSample | None]: ...
    def reset_episode(self) -> bool: ...


class BaseObservationProvider:
    """Convenience base class with no-op lifecycle helpers."""

    name = "observation"
    auto = False
    max_age_s: float | None = None

    def open(self, ctx: ObservationContext) -> None:  # noqa: D401 - protocol
        self.ctx = ctx
        self.config = dict(ctx.config or {})

    def close(self) -> None:
        return None

    def provides(self) -> Mapping[str, int]:
        return {}

    def read(self, parts: set[str], *, now: float) -> dict[str, ObservationSample | None]:
        return {name: None for name in parts}

    def reset_episode(self) -> bool:
        return False


# -- plugin loading ------------------------------------------------------------


def observation_entry_points(group: str = ENTRY_POINT_GROUP) -> list[Any]:
    eps = importlib_metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=group))
    return list(eps.get(group, ()))  # pragma: no cover - Python < 3.10 fallback


def discover_observation_plugins(group: str = ENTRY_POINT_GROUP) -> dict[str, str]:
    """Available observation plugins without importing them: name -> source."""
    found: dict[str, str] = {}
    for ep in observation_entry_points(group):
        name = getattr(ep, "name", None)
        if not isinstance(name, str) or not name or name in found:
            continue
        found[name] = f"entry-point:{getattr(ep, 'value', '?')}"
    return found


def load_observation_plugin_factory(
    name: str, group: str = ENTRY_POINT_GROUP
) -> Callable[[ObservationContext], ObservationProvider]:
    entry_point = None
    for ep in observation_entry_points(group):
        if getattr(ep, "name", None) == name:
            entry_point = ep
            break
    if entry_point is None:
        available = ", ".join(sorted(discover_observation_plugins(group))) or "none"
        raise ObservationPluginError(
            f"unknown observation plugin {name!r}; available plugins: {available}"
        )
    try:
        loaded = entry_point.load()
    except ImportError as exc:
        raise ObservationPluginError(
            f"observation plugin {name!r} is missing a dependency: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ObservationPluginError(
            f"failed to load observation plugin {name!r}: {exc}"
        ) from exc
    if isinstance(loaded, type):
        return lambda ctx: loaded()  # type: ignore[return-value]
    if not callable(loaded):
        raise ObservationPluginError(
            f"observation plugin {name!r} entry point is not callable: {loaded!r}"
        )
    return loaded


def _factory_is_auto(factory: Any) -> bool:
    return bool(getattr(factory, "auto", False))


# -- core state parts ----------------------------------------------------------


def _joint_count(actuation: Sequence[Any] | None) -> int:
    if not actuation:
        return 0
    return sum(1 for spec in actuation if getattr(spec, "kind", "joint") == "joint")


def core_part_widths(
    actuation: Sequence[Any] | None, *, action_width: int | None = None
) -> dict[str, int]:
    """Widths of the state parts the core resolves without a provider plugin."""
    wide: dict[str, int] = {}
    if not actuation:
        return wide
    joints = _joint_count(actuation)
    if joints > 0:
        wide["arm_q"] = joints
        wide["joint_pos"] = joints
        wide["arm_dq"] = joints
        wide["joint_vel"] = joints
    for spec in actuation:
        name = getattr(spec, "name", "")
        if name:
            wide[str(name)] = 1
    if action_width is not None and int(action_width) > 0:
        wide["last_action"] = int(action_width)
    elif actuation:
        wide["last_action"] = len(actuation)
    return wide


def _core_kind(part: str, width: int, actuation: Sequence[Any] | None) -> str | None:
    """Maps a contract state part name to a core source (position/velocity/gripper)."""
    if part in ("arm_q", "joint_pos"):
        return "q"
    if part in ("arm_dq", "joint_vel"):
        return "dq"
    if part == "last_action":
        return "last_action"
    if actuation:
        for spec in actuation:
            if getattr(spec, "name", "") == part:
                return "actuator:" + str(part)
        joints = _joint_count(actuation)
        lowered = part.lower()
        if width == joints and joints > 0:
            if lowered.endswith("_dq") or lowered.endswith("_vel") or lowered.endswith("_velocity"):
                return "dq"
            if (
                lowered.endswith("_q")
                or lowered.endswith("_pos")
                or lowered.endswith("_position")
                or ("arm" in lowered and not ("vel" in lowered or "dq" in lowered))
            ):
                return "q"
        grippers = [spec for spec in actuation if getattr(spec, "kind", "joint") == "gripper"]
        if width == 1 and len(grippers) == 1 and "grip" in lowered:
            return "actuator:" + str(getattr(grippers[0], "name", ""))
    return None


def resolve_core_values(
    part: str,
    width: int,
    *,
    actuation: Sequence[Any] | None,
    pos: np.ndarray,
    vel: np.ndarray,
    last_action: np.ndarray | None,
) -> np.ndarray | None:
    """Resolves one core state part from actuator position/velocity/last action."""
    pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
    vel_arr = np.asarray(vel, dtype=np.float64).reshape(-1)
    kind = _core_kind(part, width, actuation)
    if kind == "q":
        count = _joint_count(actuation) if actuation else pos_arr.size
        if width and width != count:
            return None
        if pos_arr.size < count:
            return None
        return pos_arr[:count].copy()
    if kind == "dq":
        count = _joint_count(actuation) if actuation else vel_arr.size
        if width and width != count:
            return None
        if vel_arr.size < count:
            return None
        return vel_arr[:count].copy()
    if kind == "last_action":
        if last_action is None:
            return np.zeros(width, dtype=np.float64)
        arr = np.asarray(last_action, dtype=np.float64).reshape(-1)
        if arr.size < width:
            return None
        return arr[:width].copy()
    if kind and kind.startswith("actuator:"):
        target = kind.split(":", 1)[1]
        if actuation:
            for index, spec in enumerate(actuation):
                if getattr(spec, "name", "") == target:
                    if index >= pos_arr.size:
                        return None
                    return np.array([pos_arr[index]], dtype=np.float64)
    return None


# -- pipeline ------------------------------------------------------------------


class ObservationPipeline:
    """Merges core body parts, action-adapter parts and provider plugins."""

    DEFAULT_MAX_AGE_S = 0.5

    def __init__(
        self,
        providers: Sequence[ObservationProvider] | None = None,
        *,
        max_age_s: float | None = None,
        max_age: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        actuation: Sequence[Any] | None = None,
        action_width: int | None = None,
    ) -> None:
        if max_age_s is None:
            max_age_s = max_age if max_age is not None else self.DEFAULT_MAX_AGE_S
        self.max_age_s = float(max_age_s)
        if self.max_age_s <= 0:
            raise ValueError("max_age_s must be > 0")
        self.clock = clock
        self.actuation = tuple(actuation) if actuation else None
        self.action_width = action_width
        self.providers: list[ObservationProvider] = []
        self._part_owner: dict[str, str] = {}
        self._part_width: dict[str, int] = {}
        self.provider_errors: dict[str, int] = {}
        self.load_warnings: list[str] = []
        for provider in providers or ():
            self.add_provider(provider)

    # -- registration ----------------------------------------------------------

    def add_provider(self, provider: ObservationProvider) -> None:
        name = str(getattr(provider, "name", "") or type(provider).__name__)
        if not hasattr(provider, "name"):
            setattr(provider, "name", name)
        try:
            provides = dict(provider.provides() or {})
        except Exception as exc:  # noqa: BLE001
            raise ObservationPluginError(
                f"observation provider {name!r} failed to report provides(): {exc}"
            ) from exc
        core = core_part_widths(self.actuation, action_width=self.action_width)
        duplicates: list[str] = []
        for part, width in provides.items():
            part_name = str(part)
            if not isinstance(width, (int, np.integer)) or int(width) <= 0:
                raise ObservationPluginError(
                    f"observation provider {name!r} declared invalid width {width!r} for {part_name!r}"
                )
            if part_name in self._part_owner:
                raise ObservationPluginError(
                    f"observation part {part_name!r} is provided by both "
                    f"{self._part_owner[part_name]!r} and {name!r}"
                )
            if part_name in core:
                duplicates.append(part_name)
            self._part_owner[part_name] = name
            self._part_width[part_name] = int(width)
        if duplicates:
            raise ObservationPluginError(
                f"observation provider {name!r} duplicates core state part(s): "
                f"{', '.join(sorted(duplicates))}"
            )
        self.providers.append(provider)
        self.provider_errors.setdefault(name, 0)

    @property
    def provider_names(self) -> list[str]:
        return [str(getattr(p, "name", type(p).__name__)) for p in self.providers]

    def provider_parts(self) -> dict[str, int]:
        return dict(self._part_width)

    def observation_parts(self) -> dict[str, int]:
        """All supported state parts -> width (core + providers)."""
        merged = core_part_widths(self.actuation, action_width=self.action_width)
        merged.update(self._part_width)
        return merged

    # aliases used by tests/callers
    def provides(self) -> dict[str, int]:
        return self.observation_parts()

    def available_parts(self) -> set[str]:
        return set(self.observation_parts())

    def can_resolve_core(self, part: str, width: int = 0) -> bool:
        kind = _core_kind(str(part), int(width), self.actuation)
        if kind is None:
            return False
        if kind == "last_action" and int(width) > 0 and self.action_width:
            return int(width) == int(self.action_width)
        return True

    def missing_parts(self, required: Mapping[str, int] | Sequence[str]) -> list[str]:
        available = self.available_parts()
        missing: list[str] = []
        if isinstance(required, Mapping):
            for name, width in required.items():
                if name in available or self.can_resolve_core(name, int(width)):
                    continue
                missing.append(str(name))
            return sorted(set(missing))
        return sorted({str(n) for n in required} - available)

    def preflight(self, required: Mapping[str, int] | Sequence[str]) -> list[str]:
        """Returns required state parts no core/provider can supply."""
        return self.missing_parts(required)

    # -- reading ---------------------------------------------------------------

    def _provider_owner(self, part: str) -> ObservationProvider | None:
        owner = self._part_owner.get(part)
        if owner is None:
            return None
        for provider in self.providers:
            if str(getattr(provider, "name", type(provider).__name__)) == owner:
                return provider
        return None

    def read(
        self,
        required: Mapping[str, int] | Sequence[tuple[str, int]] | Sequence[str] | set[str],
        *,
        now: float | None = None,
        core: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        pos: np.ndarray | None = None,
        vel: np.ndarray | None = None,
        last_action: np.ndarray | None = None,
    ) -> dict[str, ObservationSample]:
        """Read all required parts or raise :class:`ObservationUnavailable`.

        ``core`` may directly supply arrays for body parts; ``extra`` carries
        action-adapter observations (e.g. ``last_action``) which override core.
        """
        now = float(self.clock() if now is None else now)
        widths: dict[str, int] = {}
        if isinstance(required, Mapping):
            for name, width in required.items():
                widths[str(name)] = int(width)
        else:
            supported = self.observation_parts()
            for item in required:
                if isinstance(item, (tuple, list)) and len(item) == 2:
                    widths[str(item[0])] = int(item[1])
                else:
                    name = str(item)
                    widths[name] = int(supported.get(name, 0) or 0)
        core_map = dict(core or {})
        extra_map = dict(extra or {})

        missing: list[str] = []
        reasons: dict[str, str] = {}
        out: dict[str, ObservationSample] = {}
        provider_requests: dict[int, tuple[ObservationProvider, set[str]]] = {}
        for name, width in widths.items():
            # 1. adapter extra values override core values (e.g. last_action)
            if name in extra_map and extra_map[name] is not None:
                value = np.asarray(extra_map[name], dtype=np.float64).reshape(-1)
                if width > 0 and value.shape != (width,):
                    missing.append(name)
                    reasons[name] = f"width {value.size} != {width}"
                elif not np.isfinite(value).all():
                    missing.append(name)
                    reasons[name] = "non-finite"
                else:
                    out[name] = ObservationSample(value=value, timestamp=now, age_s=0.0)
                continue
            if name in core_map and core_map[name] is not None:
                value = np.asarray(core_map[name], dtype=np.float64).reshape(-1)
                if width > 0 and value.shape != (width,):
                    missing.append(name)
                    reasons[name] = f"width {value.size} != {width}"
                elif not np.isfinite(value).all():
                    missing.append(name)
                    reasons[name] = "non-finite"
                else:
                    out[name] = ObservationSample(value=value, timestamp=now, age_s=0.0)
                continue
            if pos is not None and vel is not None and (
                name in set(CORE_STATE_PARTS)
                or name in {getattr(s, "name", "") for s in self.actuation or ()}
                or _core_kind(name, width, self.actuation) is not None
            ):
                value = resolve_core_values(
                    name,
                    width,
                    actuation=self.actuation,
                    pos=np.asarray(pos, dtype=np.float64),
                    vel=np.asarray(vel, dtype=np.float64),
                    last_action=last_action,
                )
                if value is not None and (width <= 0 or value.shape == (width,)):
                    out[name] = ObservationSample(value=value, timestamp=now, age_s=0.0)
                    continue
                if value is not None:
                    missing.append(name)
                    reasons[name] = f"width {value.size} != {width}"
                    continue
            provider = self._provider_owner(name)
            if provider is None:
                missing.append(name)
                reasons[name] = "no provider"
                continue
            key = id(provider)
            if key not in provider_requests:
                provider_requests[key] = (provider, set())
            provider_requests[key][1].add(name)

        for provider, names in provider_requests.values():
            pname = str(getattr(provider, "name", type(provider).__name__))
            try:
                fetched = provider.read(set(names), now=now)
                if not isinstance(fetched, Mapping):
                    raise TypeError(f"read() returned {type(fetched).__name__}, expected mapping")
            except Exception as exc:  # noqa: BLE001 - provider errors must not break the loop
                self.provider_errors[pname] = self.provider_errors.get(pname, 0) + 1
                for name in names:
                    missing.append(name)
                    reasons[name] = f"provider error: {type(exc).__name__}: {exc}"
                continue
            for name in names:
                sample = fetched.get(name)
                if sample is None:
                    missing.append(name)
                    reasons[name] = "missing"
                    continue
                if not isinstance(sample, ObservationSample):
                    try:
                        value = np.asarray(sample, dtype=np.float64).reshape(-1)
                        sample = ObservationSample(value=value, timestamp=now, age_s=0.0)
                    except Exception:  # noqa: BLE001
                        missing.append(name)
                        reasons[name] = "invalid sample"
                        continue
                width = widths[name]
                if not sample.valid:
                    missing.append(name)
                    reasons[name] = "invalid"
                    continue
                max_age = self.max_age_s
                provider_age = getattr(provider, "max_age_s", None)
                if provider_age is not None:
                    max_age = min(max_age, float(provider_age))
                if sample.age_s > max_age:
                    missing.append(name)
                    reasons[name] = f"stale (age={sample.age_s:.3f}s > {max_age:.3f}s)"
                    continue
                if width > 0 and sample.value.shape != (width,):
                    missing.append(name)
                    reasons[name] = f"width {sample.value.size} != {width}"
                    continue
                if not np.isfinite(sample.value).all():
                    missing.append(name)
                    reasons[name] = "non-finite"
                    continue
                out[name] = sample

        if missing:
            raise ObservationUnavailable(missing, reasons)
        return out

    def values(
        self, required: Mapping[str, int] | Sequence[tuple[str, int]] | Sequence[str], **kwargs: Any
    ) -> dict[str, np.ndarray]:
        samples = self.read(required, **kwargs)
        return {name: sample.value.copy() for name, sample in samples.items()}

    # -- lifecycle -------------------------------------------------------------

    def reset_episode(self) -> bool:
        reset_any = False
        for provider in self.providers:
            hook = getattr(provider, "reset_episode", None)
            if not callable(hook):
                continue
            try:
                if bool(hook()):
                    reset_any = True
            except Exception:  # noqa: BLE001
                pname = str(getattr(provider, "name", type(provider).__name__))
                self.provider_errors[pname] = self.provider_errors.get(pname, 0) + 1
        return reset_any

    def close(self) -> None:
        for provider in self.providers:
            hook = getattr(provider, "close", None)
            if callable(hook):
                try:
                    hook()
                except Exception:  # noqa: BLE001
                    pass


# -- configuration / builder ---------------------------------------------------


def _legacy_provider_config(cfg: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    """Injects equivalent plugin config from deprecated ``station.*`` fields."""
    out = dict(config or {})
    station = getattr(cfg, "station", None)
    if station is None:
        return out
    if "ready_center" not in out and getattr(station, "ready_center", None) is not None:
        out["ready_center"] = list(station.ready_center)
    if "drop_height_m" not in out and getattr(station, "ball_drop_height_m", None) is not None:
        out["drop_height_m"] = float(station.ball_drop_height_m)
    if "drop_velocity" not in out and getattr(station, "ball_drop_velocity", None) is not None:
        out["drop_velocity"] = list(station.ball_drop_velocity)
    if "control_hz" not in out and getattr(station, "control_hz", None) is not None:
        out["control_hz"] = float(station.control_hz)
    return out


def build_observation_pipeline(
    cfg: Any,
    driver: Any = None,
    cameras: Any = None,
    *,
    clock: Callable[[], float] = time.monotonic,
    actuation: Sequence[Any] | None = None,
    action_width: int | None = None,
    max_age_s: float | None = None,
) -> ObservationPipeline:
    """Builds the pipeline from ``cfg.observations`` (or auto-discovered plugins)."""
    if actuation is None and driver is not None and hasattr(driver, "actuation_spec"):
        try:
            actuation = tuple(driver.actuation_spec())
        except Exception:  # noqa: BLE001
            actuation = None
    entries = {
        name: entry
        for name, entry in (getattr(cfg, "observations", {}) or {}).items()
        if getattr(entry, "enabled", True)
    }
    providers: list[ObservationProvider] = []
    warnings: list[str] = []
    if entries:
        for entry_name, entry in entries.items():
            plugin = (entry.plugin or entry_name).strip()
            if not plugin:
                raise ObservationPluginError(
                    f"observations.{entry_name} has no plugin name"
                )
            factory = load_observation_plugin_factory(plugin)
            ctx = ObservationContext(
                plugin=plugin,
                config=_legacy_provider_config(cfg, entry.config or {}),
                driver=driver,
                cameras=cameras,
                cfg=cfg,
                clock=clock,
                auto=False,
            )
            provider = _instantiate_provider(plugin, factory, ctx)
            _open_provider(plugin, provider, ctx)
            if not getattr(provider, "name", None):
                setattr(provider, "name", plugin)
            providers.append(provider)
    else:
        # Auto-discover installed providers that opt in (factory.auto == True).
        seen_factories: set[int] = set()
        seen_providers: set[str] = set()
        for name in sorted(discover_observation_plugins()):
            try:
                factory = load_observation_plugin_factory(name)
            except ObservationPluginError as exc:
                warnings.append(str(exc))
                continue
            if not _factory_is_auto(factory):
                continue
            if id(factory) in seen_factories:
                continue
            seen_factories.add(id(factory))
            ctx = ObservationContext(
                plugin=name,
                config=_legacy_provider_config(cfg, {}),
                driver=driver,
                cameras=cameras,
                cfg=cfg,
                clock=clock,
                auto=True,
            )
            try:
                provider = _instantiate_provider(name, factory, ctx)
                _open_provider(name, provider, ctx)
                if not getattr(provider, "name", None):
                    setattr(provider, "name", name)
                pname = str(getattr(provider, "name", name))
                if pname in seen_providers:
                    continue
                seen_providers.add(pname)
                providers.append(provider)
            except Exception as exc:  # noqa: BLE001 - optional auto provider must not block
                warnings.append(f"auto observation plugin {name!r} skipped: {exc}")
    pipeline = ObservationPipeline(
        providers,
        clock=clock,
        actuation=actuation,
        action_width=action_width,
        max_age_s=max_age_s,
    )
    pipeline.load_warnings.extend(warnings)
    return pipeline


def _instantiate_provider(plugin: str, factory: Any, ctx: ObservationContext) -> ObservationProvider:
    try:
        if isinstance(factory, type):
            return factory(ctx)  # type: ignore[call-arg]
        return factory(ctx)
    except ObservationPluginError:
        raise
    except ImportError as exc:
        raise ObservationPluginError(
            f"observation plugin {plugin!r} is missing a dependency: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ObservationPluginError(
            f"observation plugin {plugin!r} failed to create provider: {exc}"
        ) from exc


def _open_provider(plugin: str, provider: Any, ctx: ObservationContext) -> None:
    opener = getattr(provider, "open", None)
    if not callable(opener):
        raise ObservationPluginError(f"observation plugin {plugin!r} provider has no open()")
    try:
        opener(ctx)
    except ObservationPluginError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ObservationPluginError(
            f"observation plugin {plugin!r} failed to open: {exc}"
        ) from exc


__all__ = [
    "BaseObservationProvider",
    "CORE_STATE_PARTS",
    "ENTRY_POINT_GROUP",
    "ObservationContext",
    "ObservationPipeline",
    "ObservationPluginError",
    "ObservationProvider",
    "ObservationSample",
    "ObservationUnavailable",
    "build_observation_pipeline",
    "core_part_widths",
    "discover_observation_plugins",
    "load_observation_plugin_factory",
    "observation_entry_points",
    "resolve_core_values",
]
