"""Driver registry, built-in drivers, and entry-point plugin loading (B13).

Built-in plugins: ``fake``, ``litearm`` (``driver.config.mode: real|mujoco``)
and the ``mujoco`` alias.  Legacy ``station.yaml`` files without
``driver.plugin`` keep their old meaning (``driver.mode=fake`` -> ``fake``,
``real``/``mujoco`` -> ``litearm``).

External driver packages register an entry point in the
``litearm_station.drivers`` group whose value is a factory callable
``factory(ctx: DriverContext) -> RobotDriver`` (a ``RobotDriver`` subclass is
also accepted and instantiated with the plugin options).
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import inspect
from typing import Any, Callable, Mapping

import numpy as np

from ..config import BUILTIN_DRIVER_PLUGINS, resolve_driver_plugin
from .base import ArmDriver, DriverContext, DriverError, DriverPluginError, RobotDriver
from .fake import FakeArmDriver
from .so101 import So101SimDriver, create_so101_driver

__all__ = [
    "ArmDriver",
    "BUILTIN_DRIVER_PLUGINS",
    "DriverContext",
    "DriverError",
    "DriverPluginError",
    "ENTRY_POINT_GROUP",
    "FakeArmDriver",
    "So101SimDriver",
    "RobotDriver",
    "create_driver",
    "discover_driver_plugins",
    "driver_entry_points",
    "load_driver_plugin_factory",
]

ENTRY_POINT_GROUP = "litearm_station.drivers"

_FAKE_OPTION_KEYS = {
    "max_joint_speed",
    "read_only",
    "q0",
    "control_dt",
    "ball_pos",
    "ball_vel",
    "embodiment",
}

_LITEARM_OPTION_KEYS = {
    "mode",
    "port",
    "home",
    "max_joint_speed",
    "kp_scale",
    "kd_scale",
    "require_grip",
    "set_paddle_payload",
    "project_dir",
    "read_only",
    "realtime",
    "embodiment",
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


def _create_litearm(ctx: DriverContext) -> RobotDriver:
    from .litearm import LitearmArmDriver

    options = dict(ctx.options)
    options.setdefault("max_joint_speed", ctx.max_joint_speed)
    options["read_only"] = ctx.read_only
    _reject_unknown_options(ctx.plugin, options, _LITEARM_OPTION_KEYS)
    return LitearmArmDriver(**options)  # type: ignore[arg-type]


def _create_mujoco(ctx: DriverContext) -> RobotDriver:
    options = dict(ctx.options)
    options.setdefault("mode", "mujoco")
    return _create_litearm(
        DriverContext(
            plugin=ctx.plugin,
            options=options,
            read_only=ctx.read_only,
            cfg=ctx.cfg,
            home=ctx.home,
            max_joint_speed=ctx.max_joint_speed,
        )
    )


def _create_so101(ctx: DriverContext) -> RobotDriver:
    return create_so101_driver(ctx)


_BUILTIN_FACTORIES: dict[str, Callable[[DriverContext], RobotDriver]] = {
    "fake": _create_fake,
    "litearm": _create_litearm,
    "mujoco": _create_mujoco,
    "so101": _create_so101,
}


def driver_entry_points(group: str = ENTRY_POINT_GROUP) -> list[Any]:
    """Returns raw entry points for a group (monkeypatchable in tests)."""
    eps = importlib_metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=group))
    return list(eps.get(group, ()))  # pragma: no cover - Python < 3.10 fallback


def discover_driver_plugins(group: str = ENTRY_POINT_GROUP) -> dict[str, str]:
    """Lists available plugins without importing them: name -> source description."""
    found: dict[str, str] = {name: "builtin" for name in BUILTIN_DRIVER_PLUGINS}
    for ep in driver_entry_points(group):
        name = getattr(ep, "name", None)
        if not isinstance(name, str) or not name or name in found:
            # Built-in names are reserved and cannot be overridden by installed packages.
            continue
        found[name] = f"entry-point:{getattr(ep, 'value', '?')}"
    return found


def load_driver_plugin_factory(
    name: str, group: str = ENTRY_POINT_GROUP
) -> Callable[[DriverContext], RobotDriver]:
    """Loads an external driver factory from the ``litearm_station.drivers`` group."""
    entry_point = None
    for ep in driver_entry_points(group):
        if getattr(ep, "name", None) == name:
            entry_point = ep
            break
    if entry_point is None:
        available = ", ".join(sorted(discover_driver_plugins(group)))
        raise DriverPluginError(
            f"unknown driver plugin {name!r}; available plugins: {available or 'none'}"
        )
    try:
        loaded = entry_point.load()
    except ImportError as exc:
        raise DriverPluginError(
            f"driver plugin {name!r} is missing a dependency: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - loading third-party code can fail any way
        raise DriverPluginError(f"failed to load driver plugin {name!r}: {exc}") from exc

    if isinstance(loaded, type) and issubclass(loaded, RobotDriver):
        return _class_factory(name, loaded)
    if not callable(loaded):
        raise DriverPluginError(
            f"driver plugin {name!r} entry point is not callable: {loaded!r}"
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


def _legacy_options(cfg: Any, plugin: str) -> dict[str, Any]:
    if plugin == "fake":
        return {
            "max_joint_speed": cfg.station.max_speed,
            "embodiment": cfg.robot.embodiment,
        }
    _, arm = cfg.primary_arm()
    mode = "mujoco" if plugin == "mujoco" else cfg.driver.mode
    return {
        "mode": mode,
        "port": arm.port or None,
        "home": list(arm.home),
        "max_joint_speed": cfg.station.max_speed,
        "kp_scale": arm.kp_scale,
        "kd_scale": arm.kd_scale,
        "require_grip": arm.require_grip,
        "set_paddle_payload": arm.set_paddle_payload,
        "project_dir": cfg.driver.project_dir or None,
        "realtime": cfg.driver.realtime,
        "embodiment": cfg.robot.embodiment,
    }


def _driver_options(cfg: Any, plugin: str) -> dict[str, Any]:
    config = dict(cfg.driver.config or {})
    if plugin in ("fake", "litearm", "mujoco"):
        options = _legacy_options(cfg, plugin)
        options.update(config)
        return options
    return config


def create_driver(cfg, *, read_only: bool = False, plugin: str | None = None) -> RobotDriver:
    """Create the driver selected by ``cfg.driver.plugin`` or legacy ``mode``.

    ``plugin`` overrides the configured plugin name.  Built-in plugins are
    ``fake``, ``litearm`` and ``mujoco``; any other name is resolved from the
    ``litearm_station.drivers`` entry point group.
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
