"""Driver registry, built-in ``fake`` driver, and entry-point plugin loading (B13).

Only ``fake`` (no hardware, tests/setup) is built in.  Vendor drivers are separate
packages installed on demand that register an entry point in the
``litearm_station.drivers`` group, e.g. ``litearm-driver-litearm`` (``litearm`` /
``mujoco``) or ``litearm-driver-so101`` (``so101``).  Legacy ``station.yaml`` files
without ``driver.plugin`` keep their old meaning (``driver.mode=fake`` -> ``fake``,
``real``/``mujoco`` -> plugin ``litearm``).

An entry point's value is a factory callable ``factory(ctx: DriverContext) ->
RobotDriver`` (a ``RobotDriver`` subclass is also accepted and instantiated with the
plugin options).
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import inspect
from typing import Any, Callable, Mapping

import numpy as np

from ..config import BUILTIN_DRIVER_PLUGINS, resolve_driver_plugin
from .base import ActuatorSpec, ArmDriver, DriverContext, DriverError, DriverPluginError, RobotDriver
from .fake import FakeArmDriver

__all__ = [
    "ActuatorSpec",
    "ArmDriver",
    "BUILTIN_DRIVER_PLUGINS",
    "DriverContext",
    "DriverError",
    "DriverPluginError",
    "ENTRY_POINT_GROUP",
    "FakeArmDriver",
    "RobotDriver",
    "create_driver",
    "discover_driver_plugins",
    "driver_entry_points",
    "load_driver_plugin_factory",
]

ENTRY_POINT_GROUP = "litearm_station.drivers"
POLICY_ENTRY_POINT_GROUP = "litearm_station.policies"

_FAKE_OPTION_KEYS = {
    "max_joint_speed",
    "read_only",
    "q0",
    "control_dt",
    "embodiment",
    "gripper_range",
    "gripper",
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
        hint = {
            "litearm": " (install the LiteArm driver plugin: pip install litearm-driver-litearm)",
            "mujoco": " (install the LiteArm driver plugin: pip install litearm-driver-litearm)",
            "so101": " (install the SO-101 driver plugin: pip install litearm-driver-so101)",
        }.get(name, "")
        raise DriverPluginError(
            f"unknown driver plugin {name!r}{hint}; available plugins: {available or 'none'}"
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


def load_policy_plugin_factory(name: str) -> Callable[[Any, str | None], Any]:
    """Loads a policy backend factory from the ``litearm_station.policies`` group."""
    for ep in driver_entry_points(POLICY_ENTRY_POINT_GROUP):
        if getattr(ep, "name", None) != name:
            continue
        try:
            loaded = ep.load()
        except Exception as exc:  # noqa: BLE001
            raise DriverPluginError(f"policy plugin {name!r} failed to load: {exc}") from exc
        if not callable(loaded):
            raise DriverPluginError(f"policy plugin {name!r} entry point is not callable")
        return loaded
    raise DriverPluginError(
        f"no policy plugin {name!r} is installed (e.g. install litearm-driver-litearm for "
        "policy.backend: local)"
    )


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
    ``fake``; vendor plugins (``litearm``, ``mujoco``, ``so101``, ...) are resolved
    from the ``litearm_station.drivers`` entry point group.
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
