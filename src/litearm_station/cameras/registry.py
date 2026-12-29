"""Camera type registry: built-in sources plus ``litearm_station.cameras`` plugin entry points."""

from __future__ import annotations

from importlib import metadata
from typing import Any, Callable

from ..discovery import discover_cameras
from .base import CameraError, CameraSource, FakeCamera, V4l2Camera

ENTRY_POINT_GROUP = "litearm_station.cameras"
BUILTIN_CAMERA_TYPES = ("fake", "v4l2")


def _camera_entry_points() -> dict[str, Any]:
    found: dict[str, Any] = {}
    try:
        eps = metadata.entry_points()
        selected = eps.select(group=ENTRY_POINT_GROUP) if hasattr(eps, "select") else eps.get(ENTRY_POINT_GROUP, [])
    except Exception:  # noqa: BLE001
        return found
    for ep in selected:
        if ep.name not in found:
            found[ep.name] = ep
    return found


def available_camera_types() -> list[str]:
    """Camera type names from built-ins and installed ``litearm_station.cameras`` plugins."""
    names = set(BUILTIN_CAMERA_TYPES) | set(_camera_entry_points())
    return sorted(names)


def _create_builtin(name: str, kind: str, camera_cfg: Any) -> CameraSource:
    device = getattr(camera_cfg, "device", "") or ""
    width = int(getattr(camera_cfg, "width", 640) or 640)
    height = int(getattr(camera_cfg, "height", 480) or 480)
    if kind == "fake":
        return FakeCamera(name=name)
    if kind == "v4l2":
        if not device:
            raise CameraError(f"camera {name}: type 'v4l2' needs a device path")
        return V4l2Camera(device=device, name=name, width=width, height=height)
    if kind == "":
        if not device:
            found = discover_cameras()
            device = found[0] if found else ""
        if not device:
            return FakeCamera(name=name)
        return V4l2Camera(device=device, name=name, width=width, height=height)
    raise CameraError(f"camera {name}: unknown type {kind!r}")


def create_camera(name: str, camera_cfg: Any, driver: Any = None) -> CameraSource:
    """Create a camera source by configured ``type`` (built-in or plugin entry point)."""
    kind = getattr(camera_cfg, "type", "") or ""
    if kind in ("", *BUILTIN_CAMERA_TYPES):
        return _create_builtin(name, kind, camera_cfg)
    ep = _camera_entry_points().get(kind)
    if ep is None:
        available = ", ".join(available_camera_types()) or "none"
        raise CameraError(
            f"camera {name}: unknown type {kind!r}; available camera types: {available}. "
            f"Install the hardware driver plugin that provides camera type {kind!r}."
        )
    try:
        factory: Callable[..., CameraSource] = ep.load()
    except Exception as exc:  # noqa: BLE001
        raise CameraError(f"camera {name}: failed to load camera type {kind!r}: {exc}") from exc
    try:
        return factory(name, camera_cfg, driver=driver)
    except TypeError:
        return factory(name, camera_cfg)
    except CameraError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CameraError(f"camera {name}: camera type {kind!r} failed to initialize: {exc}") from exc


__all__ = [
    "BUILTIN_CAMERA_TYPES",
    "ENTRY_POINT_GROUP",
    "available_camera_types",
    "create_camera",
]
