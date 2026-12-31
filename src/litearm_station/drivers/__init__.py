"""Driver registry: built-in ``fake`` driver plus statically referenced hardware drivers.

Only ``fake`` (no hardware, tests/setup) ships in the core package.  Hardware drivers
live in this repository's ``packages/`` monorepo as separate distributions and are
referenced by a static module registry (no entry-point metadata lookup), mirroring
how ``litearm-studio`` statically imports its ``sdk/`` packages:

* ``litearm`` -> ``litearm_driver_litearm:create`` (real LiteArm arm)
* ``mujoco``  -> ``litearm_driver_litearm_mujoco:create`` (simulation/demo)
* ``so101``   -> ``litearm_driver_so101:create`` (SO-101)

Each target is a factory callable ``factory(ctx: DriverContext) -> RobotDriver``
(a ``RobotDriver`` subclass is also accepted and instantiated with the plugin
options).  Modules are imported lazily when that driver is selected, so the core
package still works when an optional driver distribution is not installed.
Legacy ``station.yaml`` files without ``driver.plugin`` keep their old meaning
(``driver.mode=fake`` -> ``fake``, otherwise plugin ``litearm``).
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from typing import Any, Callable, Mapping

import numpy as np

from ..config import BUILTIN_DRIVER_PLUGINS, resolve_driver_plugin
from .base import ActuatorSpec, ArmDriver, DriverContext, DriverError, DriverPluginError, RobotDriver
from .fake import FakeArmDriver

__all__ = [
    "ActuatorSpec",
    "ArmDriver",
    "BUILTIN_DRIVER_PLUGINS",
    "DRIVER_PLUGIN_REGISTRY",
    "DriverContext",
    "DriverError",
    "DriverPluginError",
    "FakeArmDriver",
    "RobotDriver",
    "create_driver",
    "discover_driver_plugins",
    "load_driver_plugin_factory",
]

# Plugin name -> "python.module:attribute".  Keep this mapping static: it is the
# single source of truth for which hardware drivers the station can import.
DRIVER_PLUGIN_REGISTRY: dict[str, str] = {
    "litearm": "litearm_driver_litearm:create",
    "mujoco": "litearm_driver_litearm_mujoco:create",
    "so101": "litearm_driver_so101:create",
}

_FAKE_OPTION_KEYS = {
    "max_joint_speed",
    "read_only",
    "q0",
    "control_dt",
    "embodiment",
    "gripper_range",
    "gripper",
    "target_bias",
}


def _reject_unknown_options(plugin: str, options: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise DriverPluginError(
            f"unknown option(s) for driver plugin {plugin!r}: {', '.join(unknown)}"
        )


def _create_fake(ctx: DriverContext) -> RobotDriver:
    options = dict(ctx.options)
    options.setdefault("max_joint_speed", ctx.max_joint_speed)
    options["read_only"] = ctx.read_only
    _reject_unknown_options("fake", options, _FAKE_OPTION_KEYS)
    return FakeArmDriver(**options)  # type: ignore[arg-type]


_BUILTIN_FACTORIES: dict[str, Callable[[DriverContext], RobotDriver]] = {
    "fake": _create_fake,
}


def _module_available(module_name: str) -> bool:
    """Whether ``module_name`` can be imported without importing its parent package."""
    top = module_name.split(".", 1)[0]
    if top in sys.modules:
        return True
    try:
        return importlib.util.find_spec(top) is not None
    except (ImportError, ValueError):
        return False


def _install_hint(name: str, target: str | None) -> str:
    if not target:
        return ""
    module_name = target.partition(":")[0]
    distribution = module_name.replace("_", "-")
    return f" (install the driver package: pip install -e packages/{distribution})"


def discover_driver_plugins(registry: Mapping[str, str] | None = None) -> dict[str, str]:
    """Lists available plugins without importing them: name -> source description."""
    found: dict[str, str] = {name: "builtin" for name in BUILTIN_DRIVER_PLUGINS}
    active = DRIVER_PLUGIN_REGISTRY if registry is None else registry
    for name, target in active.items():
        if not isinstance(name, str) or not name or name in found:
            # Built-in names are reserved and cannot be overridden by registered modules.
            continue
        module_name = target.partition(":")[0]
        if _module_available(module_name):
            found[name] = f"module:{target}"
    return found


def load_driver_plugin_factory(
    name: str, registry: Mapping[str, str] | None = None
) -> Callable[[DriverContext], RobotDriver]:
    """Loads a hardware driver factory by its static registry name."""
    active = DRIVER_PLUGIN_REGISTRY if registry is None else registry
    target = active.get(name)
    if target is None:
        available = ", ".join(sorted(discover_driver_plugins(active)))
        hint = _install_hint(name, DRIVER_PLUGIN_REGISTRY.get(name))
        raise DriverPluginError(
            f"unknown driver plugin {name!r}{hint}; available plugins: {available or 'none'}"
        )
    module_name, _, attr = target.partition(":")
    if not module_name or not attr:
        raise DriverPluginError(f"invalid driver plugin target {target!r} for {name!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise DriverPluginError(
            f"driver plugin {name!r} is missing a dependency: {exc}"
            f"{_install_hint(name, target)}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - loading third-party code can fail any way
        raise DriverPluginError(f"failed to load driver plugin {name!r}: {exc}") from exc
    if not hasattr(module, attr):
        raise DriverPluginError(
            f"driver plugin {name!r} target {target!r} has no attribute {attr!r}"
        )
    loaded = getattr(module, attr)

    if isinstance(loaded, type) and issubclass(loaded, RobotDriver):
        return _class_factory(name, loaded)
    if not callable(loaded):
        raise DriverPluginError(
            f"driver plugin {name!r} target is not callable: {loaded!r}"
        )
    return loaded


def _class_factory(name: str, cls: type[RobotDriver]) -> Callable[[DriverContext], RobotDriver]:
    def factory(ctx: DriverContext) -> RobotDriver:
        kwargs: dict[str, Any] = dict(ctx.options)
        if "read_only" not in kwargs:
            try:
                params = inspect.signature(cls.__init__).parameters
            except (TypeError, ValueError):
                params = {}
            if "read_only" in params:
                kwargs["read_only"] = ctx.read_only
        return cls(**kwargs)

    factory.__name__ = f"{name}_factory"
    return factory


def _driver_options(cfg: Any, plugin: str) -> dict[str, Any]:
    config = dict(cfg.driver.config or {})
    if plugin == "fake":
        options = {
            "max_joint_speed": cfg.station.max_speed,
            "embodiment": cfg.robot.embodiment,
        }
        options.update(config)
        return options
    return config


def create_driver(cfg, *, read_only: bool = False, plugin: str | None = None) -> RobotDriver:
    """Create the driver selected by ``cfg.driver.plugin`` or legacy ``mode``.

    ``plugin`` overrides the configured plugin name.  The only built-in plugin is
    ``fake``; hardware driver packages (``litearm``, ``mujoco``, ``so101``, ...) are
    resolved through the static ``DRIVER_PLUGIN_REGISTRY`` and imported lazily.
    """
    name = (plugin or "").strip() or resolve_driver_plugin(cfg.driver)
    if name in _BUILTIN_FACTORIES:
        factory = _BUILTIN_FACTORIES[name]
    else:
        factory = load_driver_plugin_factory(name)
    options = _driver_options(cfg, name)
    _, arm = cfg.primary_arm()
    ctx = DriverContext(
        plugin=name,
        options=options,
        read_only=bool(read_only),
        cfg=cfg,
        home=np.asarray(arm.home, dtype=float),
        max_joint_speed=float(cfg.station.max_speed),
    )
    try:
        driver = factory(ctx)
    except DriverError:
        raise
    except ImportError as exc:
        raise DriverPluginError(
            f"driver plugin {name!r} is missing a dependency: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - instantiation errors are plugin failures
        raise DriverPluginError(
            f"driver plugin {name!r} failed to create driver: {exc}"
        ) from exc
    if not isinstance(driver, RobotDriver):
        raise DriverPluginError(
            f"driver plugin {name!r} returned {type(driver).__name__}, expected RobotDriver"
        )
    if read_only and not bool(getattr(driver, "read_only", False)):
        raise DriverPluginError(
            f"driver plugin {name!r} was created for a read-only dry-run but did not "
            "set read_only=True; refusing to continue"
        )
    return driver
