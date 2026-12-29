"""Station control primitives (lazy exports to avoid import cycles)."""

from __future__ import annotations

from .safety import SafetyError

__all__ = [
    "ControlConfig",
    "LinkConfig",
    "PlatformLink",
    "SafetyError",
    "StationController",
    "StationState",
]


def __getattr__(name: str):
    if name in ("ControlConfig", "StationController", "StationState"):
        from . import controller

        return getattr(controller, name)
    if name in ("LinkConfig", "PlatformLink"):
        from . import link

        return getattr(link, name)
    raise AttributeError(name)
