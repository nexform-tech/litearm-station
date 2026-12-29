"""Camera type registry: built-in sources plus statically referenced driver camera types."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from typing import Any, Callable

from ..discovery import discover_cameras
from .base import CameraError, CameraSource, FakeCamera, V4l2Camera

BUILTIN_CAMERA_TYPES = ("fake", "v4l2")

# Camera type -> "python.module:attribute".  Mirrors DRIVER_PLUGIN_REGISTRY in
# litearm_station.drivers: static references instead of entry-point discovery.
CAMERA_PLUGIN_REGISTRY: dict[str, str] = {
    "mujoco": "litearm_driver_litearm_mujoco.cameras:create_mujoco_camera",
}


def _module_available(module_name: str) -> bool:
    top = module_name.split(".", 1)[0]
    if top in sys.modules:
        return True
    try:
        return importlib.util.find_spec(top) is not None
    except (ImportError, ValueError):
        return False


def available_camera_types(registry: dict[str, str] | None = None) -> list[str]:
    """Camera type names from built-ins plus importable registered driver packages."""
    active = CAMERA_PLUGIN_REGISTRY if registry is None else registry
    names = set(BUILTIN_CAMERA_TYPES)
    for kind, target in active.items():
        if _module_available(target.partition(":")[0]):
            names.add(kind)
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
    """Create a camera source by configured ``type`` (built-in or registered driver package)."""
    kind = getattr(camera_cfg, "type", "") or ""
    if kind in ("", *BUILTIN_CAMERA_TYPES):
        return _create_builtin(name, kind, camera_cfg)
    target = CAMERA_PLUGIN_REGISTRY.get(kind)
    if target is None:
        available = ", ".join(available_camera_types()) or "none"
        raise CameraError(
            f"camera {name}: unknown type {kind!r}; available camera types: {available}. "
            f"Install the hardware driver package that provides camera type {kind!r}."
        )
    module_name, _, attr = target.partition(":")
    try:
        module = importlib.import_module(module_name)
        factory: Callable[..., CameraSource] = getattr(module, attr)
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
    "CAMERA_PLUGIN_REGISTRY",
    "available_camera_types",
    "create_camera",
]
