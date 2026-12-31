"""Contract resolution and startup preflight.

``ContractResolver`` turns a model's DreamLabs ``embodiment_config`` into an
:class:`ObservationPlan` (state parts + video roles) and an :class:`ActionPlan`
(action parts + width), then checks them against the station's actual
actuators, state sources, cameras and action width.  Any incompatibility is
reported before the control loop is allowed to drive motors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .station.safety import SafetyError
from .station.state import StateResolver, core_part_widths
from .station.tasks import parse_action_spans, parse_state_spans, validate_state_spans


@dataclass(frozen=True)
class StatePart:
    name: str
    start: int
    end: int
    width: int


@dataclass(frozen=True)
class ObservationPlan:
    parts: tuple[StatePart, ...]
    state_width: int
    video_roles: tuple[str, ...]

    @property
    def required_parts(self) -> dict[str, int]:
        return {part.name: part.width for part in self.parts}


@dataclass(frozen=True)
class ActionPlan:
    parts: tuple[StatePart, ...]
    action_width: int
    action_hz: float | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(part.name for part in self.parts)


@dataclass
class PreflightResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_parts: list[str] = field(default_factory=list)
    missing_video_roles: list[str] = field(default_factory=list)
    observation_plan: ObservationPlan | None = None
    action_plan: ActionPlan | None = None

    @property
    def video_warnings(self) -> list[str]:
        return [f"video_missing:{role}" for role in self.missing_video_roles]


def compatible_embodiment(a: str | None, b: str | None) -> bool:
    left = (a or "").strip()
    right = (b or "").strip()
    if not left or not right or left == right:
        return True
    return False


def ready_vector(
    driver: Any,
    actuation_spec: Sequence[Any],
    home: Sequence[float] | np.ndarray | None,
    *,
    gripper_home: float | None = None,
) -> np.ndarray:
    """Builds the actuator-space ready vector from a joint home pose."""
    spec = tuple(actuation_spec)
    total = len(spec)
    home_arr = None if home is None else np.asarray(home, dtype=np.float64).reshape(-1)
    if home_arr is not None and home_arr.size == total:
        return home_arr.copy()
    joint_indices = [i for i, a in enumerate(spec) if getattr(a, "kind", "joint") == "joint"]
    gripper_indices = [i for i, a in enumerate(spec) if getattr(a, "kind", "joint") != "joint"]
    if home_arr is None:
        joint_vals = np.zeros(len(joint_indices), dtype=np.float64)
    else:
        if home_arr.size != len(joint_indices):
            raise SafetyError(
                f"arms.home has {home_arr.size} values, driver actuation_spec has "
                f"{len(joint_indices)} joint actuator(s)"
            )
        joint_vals = home_arr
    out = np.zeros(total, dtype=np.float64)
    for pos, idx in enumerate(joint_indices):
        out[idx] = joint_vals[pos]
    current = None
    if gripper_indices:
        try:
            _, current, _ = driver.read_actuation()
        except Exception:  # noqa: BLE001
            current = None
    for idx in gripper_indices:
        act = spec[idx]
        if gripper_home is not None:
            value = float(gripper_home)
        elif current is not None and np.asarray(current).size > idx:
            value = float(current[idx])
        else:
            value = 0.0
        out[idx] = float(np.clip(value, float(act.lower), float(act.upper)))
    return out


class ContractResolver:
    """Validates a model contract against the station before Start."""

    def __init__(
        self,
        cfg: Any,
        driver: Any,
        state_resolver: StateResolver | None = None,
        cameras: Any = None,
        *,
        actuation_spec: Sequence[Any] | None = None,
        ready: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg
        self.driver = driver
        if actuation_spec is None and driver is not None and hasattr(driver, "actuation_spec"):
            actuation_spec = driver.actuation_spec()
        self.actuation = tuple(actuation_spec or ())
        self.state_resolver = state_resolver or StateResolver(driver, actuation=self.actuation)
        self.cameras = cameras
        self.ready = ready
        self.warnings: list[str] = []

    # -- plan parsing ----------------------------------------------------------

    def observation_plan(self, config: Mapping[str, Any]) -> ObservationPlan:
        try:
            state_spans = parse_state_spans(config)
            if not state_spans:
                raise SafetyError("embodiment_config.state must name at least one part")
            width = validate_state_spans(state_spans)
        except SafetyError as exc:
            raise ValueError(f"invalid embodiment_config.state: {exc}") from exc
        parts = tuple(
            StatePart(name=name, start=start, end=end, width=end - start)
            for name, start, end in state_spans
        )
        video = config.get("video")
        roles: tuple[str, ...] = ()
        if isinstance(video, Mapping) and video:
            roles = tuple(str(role) for role in video.keys())
        return ObservationPlan(parts=parts, state_width=width, video_roles=roles)

    def action_plan(self, config: Mapping[str, Any], *, action_hz: float | None = None) -> ActionPlan:
        try:
            spans = parse_action_spans(config)
            if not spans:
                raise SafetyError("embodiment_config.action must name at least one part")
            width = validate_state_spans(spans)
        except SafetyError as exc:
            raise ValueError(f"invalid embodiment_config.action: {exc}") from exc
        parts = tuple(
            StatePart(name=name, start=start, end=end, width=end - start)
            for name, start, end in spans
        )
        return ActionPlan(parts=parts, action_width=width, action_hz=action_hz)

    # -- preflight -------------------------------------------------------------

    def _contract_from(self, policy: Any, embodiment_config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
        if isinstance(embodiment_config, Mapping):
            return embodiment_config
        if policy is not None:
            config = getattr(policy, "embodiment_config", None)
            if isinstance(config, Mapping):
                return config
        return None

    def _required_capabilities(self, policy: Any, model: Any) -> list[str]:
        caps: list[str] = []
        for value in (
            getattr(policy, "required_capabilities", ()) if policy is not None else (),
            getattr(model, "required_capabilities", ()) if model is not None else (),
        ):
            if isinstance(value, (list, tuple, set)):
                for item in value:
                    if str(item) and str(item) not in caps:
                        caps.append(str(item))
        capabilities = getattr(model, "capabilities", None) if model is not None else None
        if isinstance(capabilities, Mapping):
            declared = capabilities.get("required_capabilities")
            if isinstance(declared, (list, tuple, set)):
                for item in declared:
                    if str(item) and str(item) not in caps:
                        caps.append(str(item))
        return caps

    def _required_video_roles(self, policy: Any, model: Any) -> set[str]:
        roles: set[str] = set()
        for value in (
            getattr(getattr(self.cfg, "policy", None), "require_video_roles", ()),
            getattr(policy, "required_video_roles", ()) if policy is not None else (),
            getattr(model, "required_video_roles", ()) if model is not None else (),
        ):
            if isinstance(value, (list, tuple, set)):
                roles.update(str(v) for v in value)
        caps = getattr(model, "capabilities", None) if model is not None else None
        if isinstance(caps, Mapping):
            required = caps.get("required_video_roles")
            if isinstance(required, (list, tuple, set)):
                roles.update(str(v) for v in required)
        for cap in self._required_capabilities(policy, model):
            if cap.startswith("video.") and len(cap) > len("video."):
                roles.add(cap.split(".", 1)[1])
        return roles

    def preflight(
        self,
        policy: Any = None,
        *,
        embodiment_config: Mapping[str, Any] | None = None,
        model: Any = None,
        action_space: str | None = None,
        action_hz: float | None = None,
        require_video: bool = False,
    ) -> PreflightResult:
        errors: list[str] = []
        warnings: list[str] = []
        missing_parts: list[str] = []
        missing_video: list[str] = []
        space = str(action_space or getattr(getattr(self.cfg, "policy", None), "action_space", "joint") or "joint")

        if isinstance(policy, Mapping) and embodiment_config is None:
            embodiment_config = policy
            policy = None
        if model is None and policy is not None:
            model = getattr(policy, "model_record", None)
        embodiment = (getattr(getattr(self.cfg, "robot", None), "embodiment", "") or "").strip()
        model_embodiment = getattr(model, "embodiment", None) if model is not None else None
        if model_embodiment and embodiment and not compatible_embodiment(str(model_embodiment), embodiment):
            errors.append(
                f"model embodiment {model_embodiment!r} does not match device embodiment {embodiment!r}"
            )

        config = self._contract_from(policy, embodiment_config)
        if not isinstance(config, Mapping):
            return PreflightResult(
                ok=False,
                errors=errors + ["model has no embodiment_config"],
                warnings=warnings,
            )
        obs_plan: ObservationPlan | None = None
        action_plan: ActionPlan | None = None
        try:
            obs_plan = self.observation_plan(config)
        except ValueError as exc:
            errors.append(str(exc))
        try:
            action_plan = self.action_plan(config, action_hz=action_hz)
        except ValueError as exc:
            errors.append(str(exc))

        # Action width / part mapping match.
        if action_plan is not None and self.actuation:
            if space == "eef":
                try:
                    from .station.eef import parse_eef_action_parts

                    rotation = str(
                        (getattr(getattr(self.cfg, "policy", None), "eef", None) or {}).get(
                            "rotation", "rot6"
                        )
                        if isinstance(getattr(getattr(self.cfg, "policy", None), "eef", None), Mapping)
                        else "rot6"
                    )
                    parse_eef_action_parts(
                        [(part.name, part.start, part.end) for part in action_plan.parts],
                        rotation=rotation,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"invalid EEF action contract: {exc}")
            else:
                if action_plan.action_width != len(self.actuation):
                    errors.append(
                        f"contract action width {action_plan.action_width} does not match actuator "
                        f"count {len(self.actuation)}"
                    )
                elif isinstance(config, Mapping):
                    try:
                        from .station.action_transform import check_action_part_mapping

                        transform_cfg = getattr(getattr(self.cfg, "policy", None), "action_transform", None)
                        mapping_errors = check_action_part_mapping(
                            config, self.actuation, transform_cfg
                        )
                    except Exception as exc:  # noqa: BLE001
                        mapping_errors = [str(exc)]
                    for msg in mapping_errors:
                        errors.append(f"action part mapping: {msg}")

        # Required capabilities vs enabled perception providers.
        required_caps = self._required_capabilities(policy, model)
        if required_caps:
            enabled_caps = []
            caps_getter = getattr(self.state_resolver, "capabilities", None)
            if callable(caps_getter):
                try:
                    enabled_caps = [str(c) for c in (caps_getter() or ())]
                except Exception:  # noqa: BLE001
                    enabled_caps = []
            for cap in required_caps:
                if cap.startswith("video."):
                    continue  # checked by required video role handling below
                if cap not in enabled_caps:
                    errors.append(
                        f"missing capability {cap!r} (required_capabilities: {', '.join(required_caps)}); "
                        "install/enable a perception provider declaring this capability in "
                        "station.yaml perception.providers"
                    )

        # State parts availability.
        if obs_plan is not None:
            available = self.state_resolver.available_parts()
            for name, width in obs_plan.required_parts.items():
                if name not in available:
                    if self.state_resolver.can_resolve_core(name, int(width)):
                        continue
                    missing_parts.append(name)
                    continue
                known = available.get(name)
                if known is not None and int(known) != int(width):
                    errors.append(
                        f"state part {name!r} width {width} does not match available width {known}"
                    )
            if missing_parts:
                driver_name = getattr(self.driver, "name", type(self.driver).__name__)
                required_caps = self._required_capabilities(policy, model)
                cap_text = (
                    f" (required_capabilities: {', '.join(required_caps)})" if required_caps else ""
                )
                provider_hint = (
                    f"enable the driver/task perception plugin providing {', '.join(required_caps)}"
                    if required_caps
                    else "install/enable the hardware driver plugin or task perception plugin that provides them"
                )
                errors.append(
                    f"missing state part(s) {missing_parts}{cap_text} for driver {driver_name!r}; "
                    f"{provider_hint} (see the model bundle README; litearm-demo-core needs only arm_q/arm_dq)"
                )

        # Video roles.
        if obs_plan is not None and obs_plan.video_roles:
            required_roles = self._required_video_roles(policy, model)
            if require_video:
                required_roles |= set(obs_plan.video_roles)
            for role in obs_plan.video_roles:
                cam_name = None
                if self.cameras is not None and hasattr(self.cameras, "camera_for_role"):
                    cam_name = self.cameras.camera_for_role(role)
                elif getattr(self.cfg, "cameras", None):
                    if role in self.cfg.cameras:
                        cam_name = role
                    else:
                        for name, cam in self.cfg.cameras.items():
                            if (getattr(cam, "role", "") or "") == role:
                                cam_name = name
                                break
                        if cam_name is None:
                            explicit = (getattr(self.cfg.policy, "video_roles", {}) or {}).get(role)
                            if explicit in self.cfg.cameras:
                                cam_name = explicit
                if cam_name is None:
                    missing_video.append(role)
                    warnings.append(f"video_missing:{role}")
                    if role in required_roles:
                        errors.append(f"required video role {role!r} has no configured camera")

        self.warnings.extend(warnings)
        return PreflightResult(
            ok=not errors,
            errors=errors,
            warnings=warnings,
            missing_parts=missing_parts,
            missing_video_roles=missing_video,
            observation_plan=obs_plan,
            action_plan=action_plan,
        )

    def resolve(self, embodiment_config: Mapping[str, Any] | Any = None, **kwargs: Any) -> PreflightResult:
        """Convenience: preflight a contract mapping or policy object."""
        if isinstance(embodiment_config, Mapping):
            return self.preflight(embodiment_config=embodiment_config, **kwargs)
        return self.preflight(embodiment_config, **kwargs)

    def preflight_or_raise(self, *args: Any, **kwargs: Any) -> PreflightResult:
        result = self.preflight(*args, **kwargs)
        if not result.ok:
            from .station.policy import PolicyCompatibilityError

            raise PolicyCompatibilityError("; ".join(result.errors))
        return result

    def report(self, policy: Any = None, **kwargs: Any) -> dict[str, Any]:
        """JSON-serializable preflight report used by ``litearm doctor``."""
        res = self.preflight(policy, **kwargs)
        available = sorted(self.state_resolver.available_parts())
        _ = core_part_widths  # keep import available for callers
        space = kwargs.get("action_space") or getattr(
            getattr(self.cfg, "policy", None), "action_space", "joint"
        ) or "joint"
        return {
            "ok": res.ok,
            "errors": list(res.errors),
            "warnings": list(res.warnings),
            "missing_parts": list(res.missing_parts),
            "missing_video_roles": list(res.missing_video_roles),
            "actuators": [getattr(a, "name", str(a)) for a in self.actuation],
            "observation_parts": res.observation_plan.required_parts if res.observation_plan else {},
            "video_roles": list(res.observation_plan.video_roles) if res.observation_plan else [],
            "available_state_parts": available,
            "action_space": space,
            "action_width": res.action_plan.action_width if res.action_plan else 0,
            "action_parts": list(res.action_plan.names) if res.action_plan else [],
        }


__all__ = [
    "ActionPlan",
    "ContractResolver",
    "ObservationPlan",
    "PreflightResult",
    "StatePart",
    "compatible_embodiment",
    "ready_vector",
]
