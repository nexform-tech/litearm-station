"""Generic state-part resolution for model contracts.

The core supplies body-state parts from the actuator vector (positions / velocities) and
asks the active driver for any extra local state parts it advertises through
``local_state_parts()`` / ``read_local_state_parts()``.  Unknown state part names are
reported as missing so Start can be refused locally before any motor command.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

from .safety import SafetyError


class StateUnavailable(Exception):
    """One or more required state parts are missing or invalid."""

    def __init__(self, missing: Sequence[str], reasons: Mapping[str, str] | None = None) -> None:
        self.missing = list(missing)
        self.reasons = dict(reasons or {})
        detail = ", ".join(
            f"{name} ({self.reasons[name]})" if name in self.reasons else name
            for name in self.missing
        )
        super().__init__(f"state part(s) unavailable: {detail}")


def _joint_count(actuation: Sequence[Any] | None) -> int:
    if not actuation:
        return 0
    return sum(1 for spec in actuation if getattr(spec, "kind", "joint") == "joint")


def core_part_widths(actuation: Sequence[Any] | None) -> dict[str, int]:
    """Widths of state parts the core resolves from the actuator vector."""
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
    return wide


def core_kind(part: str, width: int, actuation: Sequence[Any] | None) -> str | None:
    """Maps a contract state part name to a core source (position/velocity/actuator)."""
    if part in ("arm_q", "joint_pos"):
        return "q"
    if part in ("arm_dq", "joint_vel"):
        return "dq"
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
) -> np.ndarray | None:
    """Resolves one core state part from actuator position/velocity."""
    pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
    vel_arr = np.asarray(vel, dtype=np.float64).reshape(-1)
    kind = core_kind(part, width, actuation)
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
    if kind and kind.startswith("actuator:"):
        target = kind.split(":", 1)[1]
        if actuation:
            for index, spec in enumerate(actuation):
                if getattr(spec, "name", "") == target:
                    if index >= pos_arr.size:
                        return None
                    return np.array([pos_arr[index]], dtype=np.float64)
    return None


class StateResolver:
    """Resolves model-contract state parts from the actuator vector and driver local state."""

    def __init__(
        self,
        driver: Any = None,
        *,
        actuation: Sequence[Any] | None = None,
        clock=time.monotonic,
        providers: Sequence[Any] | None = None,
    ) -> None:
        self.driver = driver
        if actuation is None and driver is not None and hasattr(driver, "actuation_spec"):
            actuation = driver.actuation_spec()
        self.actuation = tuple(actuation or ())
        self.clock = clock
        self.load_warnings: list[str] = []
        self._local_parts: dict[str, int] | None = None
        self.providers: list[Any] = []
        self._provider_parts_cache: dict[str, int] | None = None
        for provider in providers or ():
            self.add_provider(provider)

    def add_provider(self, provider: Any) -> None:
        if provider is None:
            return
        parts = self._read_provider_parts(provider)
        existing = set(core_part_widths(self.actuation)) | set(self._driver_local_parts())
        for name in parts:
            if name in existing:
                self.load_warnings.append(
                    f"state part {name!r} is provided by both a core/driver source and "
                    f"perception provider {getattr(provider, 'name', type(provider).__name__)!r}; "
                    "the perception provider wins"
                )
        self.providers.append(provider)
        self._provider_parts_cache = None

    def _read_provider_parts(self, provider: Any) -> dict[str, int]:
        getter = getattr(provider, "parts", None)
        if not callable(getter):
            return {}
        try:
            raw = getter() or {}
        except Exception as exc:  # noqa: BLE001
            self.load_warnings.append(
                f"perception provider {getattr(provider, 'name', type(provider).__name__)} parts() failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return {}
        parts: dict[str, int] = {}
        if isinstance(raw, Mapping):
            for name, width in raw.items():
                if (
                    isinstance(name, str)
                    and name
                    and isinstance(width, int)
                    and not isinstance(width, bool)
                    and width > 0
                ):
                    parts[name] = width
        return parts

    def _provider_parts(self) -> dict[str, int]:
        if self._provider_parts_cache is not None:
            return self._provider_parts_cache
        merged: dict[str, int] = {}
        for provider in self.providers:
            for name, width in self._read_provider_parts(provider).items():
                if name in merged and merged[name] != width:
                    self.load_warnings.append(
                        f"state part {name!r} width {width} from provider "
                        f"{getattr(provider, 'name', type(provider).__name__)!r} overrides width {merged[name]}"
                    )
                merged[name] = width
        self._provider_parts_cache = merged
        return merged

    def capabilities(self) -> list[str]:
        caps: list[str] = []
        for provider in self.providers:
            getter = getattr(provider, "capabilities", None)
            if not callable(getter):
                continue
            try:
                raw = getter()
            except Exception:  # noqa: BLE001
                continue
            for item in raw or ():
                text = str(item)
                if text and text not in caps:
                    caps.append(text)
        return caps

    def _driver_local_parts(self) -> dict[str, int]:
        if self._local_parts is not None:
            return self._local_parts
        parts: dict[str, int] = {}
        getter = getattr(self.driver, "local_state_parts", None)
        if callable(getter):
            try:
                raw = getter() or {}
                if isinstance(raw, Mapping):
                    for name, width in raw.items():
                        if (
                            isinstance(name, str)
                            and name
                            and isinstance(width, int)
                            and not isinstance(width, bool)
                            and width > 0
                        ):
                            parts[name] = width
                        else:
                            self.load_warnings.append(f"ignored invalid local state part {name!r}")
            except Exception as exc:  # noqa: BLE001 - driver capability query must not crash
                self.load_warnings.append(f"local_state_parts failed: {type(exc).__name__}: {exc}")
        self._local_parts = parts
        return parts

    def available_parts(self) -> dict[str, int]:
        merged = core_part_widths(self.actuation)
        # Phase 2: the controller feeds back the last actuation target actually written.
        if self.actuation:
            merged.setdefault("last_action", len(self.actuation))
        for name, width in self._driver_local_parts().items():
            if name not in merged:
                merged[name] = width
        for name, width in self._provider_parts().items():
            merged[name] = width
        return merged

    def observation_parts(self) -> dict[str, int]:
        return self.available_parts()

    def can_resolve_core(self, part: str, width: int = 0) -> bool:
        kind = core_kind(part, int(width), self.actuation)
        if kind is None:
            return False
        if width <= 0:
            return True
        return part in core_part_widths(self.actuation) and core_part_widths(self.actuation)[part] == int(width)

    def missing_parts(self, required: Mapping[str, int] | Sequence[str]) -> list[str]:
        available = self.available_parts()
        if isinstance(required, Mapping):
            names = [str(name) for name in required]
        else:
            names = [str(name) for name in required]
        missing: list[str] = []
        for name in names:
            if name in available:
                continue
            # Width-less lookup for suffixed generic parts is resolved at read time;
            # preflight only knows widths from the contract mapping.
            if isinstance(required, Mapping) and self.can_resolve_core(name, int(required[name])):
                continue
            missing.append(name)
        return missing

    def read(
        self,
        required: Mapping[str, int] | Sequence[str],
        *,
        now: float | None = None,
        pos: np.ndarray | None = None,
        vel: np.ndarray | None = None,
        observations: Mapping[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        """Read all required parts or raise :class:`StateUnavailable`."""
        now = float(self.clock() if now is None else now)
        if isinstance(required, Mapping):
            widths = {str(name): int(width) for name, width in required.items()}
        else:
            available = self.available_parts()
            widths = {str(name): int(available.get(str(name), 0) or 0) for name in required}
        pos_arr = None if pos is None else np.asarray(pos, dtype=np.float64).reshape(-1)
        vel_arr = None if vel is None else np.asarray(vel, dtype=np.float64).reshape(-1)
        local_available = self._driver_local_parts()
        provider_parts = self._provider_parts()
        provider_requests: dict[Any, dict[str, int]] = {}
        explicit = dict(observations or {})

        out: dict[str, np.ndarray] = {}
        missing: list[str] = []
        reasons: dict[str, str] = {}
        local_requests: list[str] = []

        def accept(name: str, width: int, value: Any) -> None:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
            if width > 0 and arr.shape != (width,):
                missing.append(name)
                reasons[name] = f"width {arr.size} != {width}"
            elif not np.isfinite(arr).all():
                missing.append(name)
                reasons[name] = "non-finite"
            else:
                out[name] = arr.copy()

        for name, width in widths.items():
            if name in explicit and explicit[name] is not None:
                accept(name, width, explicit[name])
                continue
            if name in provider_parts:
                if width > 0 and provider_parts[name] != width:
                    missing.append(name)
                    reasons[name] = f"provider width {provider_parts[name]} != contract width {width}"
                    continue
                for provider in self.providers:
                    if name in self._read_provider_parts(provider):
                        provider_requests.setdefault(id(provider), (provider, {}))[1][name] = width
                        break
                continue
            if pos_arr is not None and vel_arr is not None and core_kind(name, width, self.actuation) is not None:
                value = resolve_core_values(
                    name, width, actuation=self.actuation, pos=pos_arr, vel=vel_arr
                )
                if value is None:
                    missing.append(name)
                    reasons[name] = "core state unavailable"
                else:
                    accept(name, width, value)
                continue
            if name in local_available:
                if width > 0 and local_available[name] != width:
                    missing.append(name)
                    reasons[name] = f"width {local_available[name]} != contract width {width}"
                else:
                    local_requests.append(name)
                continue
            missing.append(name)
            reasons[name] = "no driver local state provider"

        if provider_requests:
            for entry in provider_requests.values():
                provider, requested = entry
                try:
                    fetched_provider = provider.read(requested, now=now)
                except Exception as exc:  # noqa: BLE001
                    for name in requested:
                        missing.append(name)
                        reasons[name] = (
                            f"provider {getattr(provider, 'name', '?')} error: "
                            f"{type(exc).__name__}: {exc}"
                        )
                    continue
                if not isinstance(fetched_provider, Mapping):
                    for name in requested:
                        missing.append(name)
                        reasons[name] = "perception provider returned invalid mapping"
                    continue
                for name, width in requested.items():
                    value = fetched_provider.get(name)
                    if value is None:
                        missing.append(name)
                        reasons[name] = "missing"
                    else:
                        accept(name, width, value)

        if local_requests:
            reader = getattr(self.driver, "read_local_state_parts", None)
            fetched: Any = None
            if callable(reader):
                try:
                    fetched = reader(set(local_requests))
                except Exception as exc:  # noqa: BLE001
                    for name in local_requests:
                        missing.append(name)
                        reasons[name] = f"driver local state error: {type(exc).__name__}: {exc}"
                else:
                    if not isinstance(fetched, Mapping):
                        for name in local_requests:
                            missing.append(name)
                            reasons[name] = "driver local state returned invalid mapping"
                        fetched = {}
            else:
                for name in local_requests:
                    missing.append(name)
                    reasons[name] = "driver has no read_local_state_parts"
            for name in local_requests:
                if any(name == m for m in missing):
                    continue
                value = fetched.get(name) if isinstance(fetched, Mapping) else None
                if value is None:
                    missing.append(name)
                    reasons[name] = "missing"
                else:
                    accept(name, widths[name], value)

        if missing:
            raise StateUnavailable(missing, reasons)
        _ = now
        return out

    def reset_episode(self) -> bool:
        hook = getattr(self.driver, "reset_episode", None)
        if not callable(hook):
            return False
        try:
            return bool(hook())
        except Exception as exc:  # noqa: BLE001
            raise SafetyError(f"driver episode reset failed: {exc}") from exc

    def close(self) -> None:
        return None


__all__ = [
    "StateResolver",
    "StateUnavailable",
    "core_kind",
    "core_part_widths",
    "resolve_core_values",
]
