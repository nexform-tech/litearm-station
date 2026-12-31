"""Perception state plugins (task-aware state parts such as object state).

Plugins implement :class:`StateProvider` and are listed in
``station.yaml`` under ``perception.providers``.  A small static registry maps
provider names to factories (``module:attribute`` or a callable), mirroring
``drivers.DRIVER_PLUGIN_REGISTRY``.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class StateProvider(Protocol):
    name: str

    def parts(self) -> dict[str, int]: ...

    def read(self, parts: Mapping[str, int], *, now: float) -> dict[str, Any]: ...

    def capabilities(self) -> list[str]: ...

    def close(self) -> None: ...


# Plugin name -> "python.module:attribute" (or callable in tests).
STATION_STATE_PROVIDER_REGISTRY: dict[str, Any] = {
    "observer": "litearm_observer:create",
}


class ProviderLoadError(Exception):
    """A configured perception provider cannot be loaded."""


@dataclass
class ProviderContext:
    provider: str
    options: Mapping[str, Any] = field(default_factory=dict)
    cfg: Any = None
    driver: Any = None


def _resolve_factory(target: Any) -> Callable[..., Any]:
    if callable(target) and not isinstance(target, str):
        return target
    if not isinstance(target, str) or ":" not in target:
        raise ProviderLoadError(f"invalid provider factory target: {target!r}")
    module_name, attr = target.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ProviderLoadError(
            f"provider module {module_name!r} is not installed ({exc}); install the plugin package "
            f"({module_name.replace('_', '-')}) and enable it in perception.providers"
        ) from exc
    factory = getattr(module, attr, None)
    if not callable(factory):
        raise ProviderLoadError(f"provider factory {target!r} is not callable")
    return factory


def _call_factory(factory: Callable[..., Any], ctx: ProviderContext) -> Any:
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(ctx)
    params = list(sig.parameters.values())
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if accepts_kwargs or any(p.name in ("ctx", "context") for p in params):
        return factory(ctx)
    required = [
        p for p in params
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    if not required:
        return factory()
    if any(p.name in ("options", "config") for p in required):
        return factory(dict(ctx.options))
    return factory(ctx)


def create_state_provider(
    name: str,
    options: Mapping[str, Any] | None = None,
    *,
    cfg: Any = None,
    driver: Any = None,
    registry: Mapping[str, Any] | None = None,
) -> StateProvider:
    active = STATION_STATE_PROVIDER_REGISTRY if registry is None else registry
    if name not in active:
        raise ProviderLoadError(
            f"unknown perception provider {name!r}; available: {', '.join(sorted(active)) or 'none'}"
        )
    try:
        factory = _resolve_factory(active[name])
    except ProviderLoadError:
        raise
    ctx = ProviderContext(provider=name, options=dict(options or {}), cfg=cfg, driver=driver)
    try:
        provider = _call_factory(factory, ctx)
    except Exception as exc:  # noqa: BLE001
        raise ProviderLoadError(
            f"perception provider {name!r} failed to start: {type(exc).__name__}: {exc}"
        ) from exc
    if provider is None:
        raise ProviderLoadError(f"perception provider {name!r} factory returned None")
    for attr in ("parts", "read", "capabilities", "close"):
        if not callable(getattr(provider, attr, None)):
            raise ProviderLoadError(f"perception provider {name!r} lacks {attr}()")
    if not getattr(provider, "name", ""):
        try:
            provider.name = name
        except Exception:  # noqa: BLE001
            pass
    opener = getattr(provider, "open", None)
    if callable(opener):
        opener()
    return provider


def load_state_providers(
    cfg: Any,
    *,
    driver: Any = None,
    registry: Mapping[str, Any] | None = None,
) -> list[StateProvider]:
    perception = getattr(cfg, "perception", cfg)
    names = list(getattr(perception, "providers", ()) or ())
    configs = dict(getattr(perception, "config", {}) or {})
    providers: list[StateProvider] = []
    seen: set[str] = set()
    try:
        for name in names:
            key = str(name)
            if not key or key in seen:
                continue
            seen.add(key)
            options = configs.get(key) if isinstance(configs.get(key), Mapping) else {}
            providers.append(
                create_state_provider(key, options, cfg=cfg, driver=driver, registry=registry)
            )
    except Exception:
        close_state_providers(providers)
        raise
    return providers


def close_state_providers(providers: Sequence[Any]) -> None:
    for provider in providers:
        close = getattr(provider, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass


def provider_capabilities(providers: Sequence[Any]) -> list[str]:
    caps: list[str] = []
    for provider in providers:
        try:
            raw = provider.capabilities()
        except Exception:  # noqa: BLE001
            raw = ()
        for item in raw or ():
            text = str(item)
            if text and text not in caps:
                caps.append(text)
    return caps


__all__ = [
    "ProviderContext",
    "ProviderLoadError",
    "STATION_STATE_PROVIDER_REGISTRY",
    "StateProvider",
    "close_state_providers",
    "create_state_provider",
    "load_state_providers",
    "provider_capabilities",
]
