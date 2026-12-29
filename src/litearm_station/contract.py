"""Contract resolution and startup preflight.

``ContractResolver`` turns a model's DreamLabs ``embodiment_config`` into an
:class:`ObservationPlan` (state parts + video roles) and an :class:`ActionPlan`
(action parts + width), then checks them against the station's actual
actuators, observation pipeline, cameras and action adapters.  Any incompatibility
is reported before the control loop is allowed to drive motors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .actions import (
    ActionAdapter,
    ActionAdapterError,
    ActionAdapterRegistry,
    default_action_adapter_registry,
    resolve_action_adapter,
)
from .observations import ObservationPipeline
from .station.safety import SafetyError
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
    action_adapter: str = ""
    adapter: ActionAdapter | None = None

    @property
    def video_warnings(self) -> list[str]:
        return [f"video_missing:{role}" for role in self.missing_video_roles]


def compatible_embodiment(a: str | None, b: str | None) -> bool:
    left = (a or "").strip()
    right = (b or "").strip()
    if not left or not right or left == right:
        return True
    aliases = {"litearm": "litearm-pingpong", "litearm-pingpong": "litearm", "so101-sim": "so101"}
    return aliases.get(left) == right or aliases.get(right) == left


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
        pipeline: ObservationPipeline | None = None,
        cameras: Any = None,
        *,
        actuation_spec: Sequence[Any] | None = None,
        adapter_registry: ActionAdapterRegistry | None = None,
        ready: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg
        self.driver = driver
        if actuation_spec is None and driver is not None and hasattr(driver, "actuation_spec"):
            actuation_spec = driver.actuation_spec()
        self.actuation = tuple(actuation_spec or ())
        self.pipeline = pipeline
        self.cameras = cameras
        self.adapter_registry = adapter_registry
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
        return roles

    def preflight(
        self,
        policy: Any = None,
        *,
        embodiment_config: Mapping[str, Any] | None = None,
        model: Any = None,
        action_space: str | None = None,
        adapter_name: str | None = None,
        action_hz: float | None = None,
        require_video: bool = False,
    ) -> PreflightResult:
        errors: list[str] = []
        warnings: list[str] = []
        missing_parts: list[str] = []
        missing_video: list[str] = []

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

        # Actuator width match.
        if action_plan is not None and self.actuation:
            if action_plan.action_width != len(self.actuation):
                errors.append(
                    f"contract action width {action_plan.action_width} does not match actuator "
                    f"count {len(self.actuation)}"
                )

        # Observation parts availability.
        if obs_plan is not None and self.pipeline is not None:
            available = self.pipeline.available_parts()
            provider_parts = self.pipeline.observation_parts()
            for name, width in obs_plan.required_parts.items():
                if name not in available:
                    if hasattr(self.pipeline, "can_resolve_core") and self.pipeline.can_resolve_core(name, int(width)):
                        continue
                    missing_parts.append(name)
                    continue
                known = provider_parts.get(name)
                if known is not None and int(known) != int(width):
                    errors.append(
                        f"state part {name!r} width {width} does not match provider width {known}"
                    )
            if missing_parts:
                installed = ", ".join(sorted(self.pipeline.provider_names)) or "none"
                errors.append(
                    f"missing observation state part(s) {missing_parts} (installed providers: {installed})"
                )
        elif obs_plan is not None and self.pipeline is None:
            # Without a pipeline only core parts are resolvable.
            from .observations import core_part_widths

            supported = core_part_widths(self.actuation, action_width=action_plan.action_width if action_plan else None)
            missing_parts = sorted(set(obs_plan.required_parts) - set(supported))
            if missing_parts:
                errors.append(f"missing observation state part(s) {missing_parts}")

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
                        errors.append(
                            f"required video role {role!r} has no configured camera"
                        )

        # Action adapter selection/configuration.
        adapter: ActionAdapter | None = None
        adapter_label = ""
        if action_plan is not None and self.actuation:
            registry = self.adapter_registry or default_action_adapter_registry()
            space = action_space or "joint"
            try:
                adapter = resolve_action_adapter(
                    cfg=self.cfg,
                    contract=config,
                    embodiment=embodiment or getattr(self.driver, "embodiment_id", "robot"),
                    action_space=space,
                    actuation=self.actuation,
                    model=policy if policy is not None else model,
                    registry=registry,
                    ready=self.ready,
                    adapter_name=adapter_name,
                )
                adapter_label = str(getattr(adapter, "name", type(adapter).__name__))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"no compatible action adapter: {exc}")

        self.warnings.extend(warnings)
        return PreflightResult(
            ok=not errors,
            errors=errors,
            warnings=warnings,
            missing_parts=missing_parts,
            missing_video_roles=missing_video,
            observation_plan=obs_plan,
            action_plan=action_plan,
            action_adapter=adapter_label,
            adapter=adapter,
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
        return {
            "ok": res.ok,
            "errors": list(res.errors),
            "warnings": list(res.warnings),
            "missing_parts": list(res.missing_parts),
            "missing_video_roles": list(res.missing_video_roles),
            "action_adapter": res.action_adapter,
            "actuators": [getattr(a, "name", str(a)) for a in self.actuation],
            "observation_parts": res.observation_plan.required_parts if res.observation_plan else {},
            "video_roles": list(res.observation_plan.video_roles) if res.observation_plan else [],
            "available_providers": self.pipeline.provider_names if self.pipeline is not None else [],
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
