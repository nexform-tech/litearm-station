"""Station config (``~/.litearm/station.yaml``) and credentials (``~/.litearm/credentials``).

Paths are resolved from the environment so tests and multiple stations can use
separate homes without code changes:

* ``LITEARM_HOME`` — default ``~/.litearm``
* ``LITEARM_STATION_CONFIG`` — overrides ``$LITEARM_HOME/station.yaml``
* ``LITEARM_CREDENTIALS`` — overrides ``$LITEARM_HOME/credentials``
"""

from __future__ import annotations

import copy
import json
import math
import os
import warnings
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

STATION_VERSION = "0.1.0"

# Dev-loopback defaults only; real deployments set these in credentials/station.yaml
# or through LITEARM_API_URL / LITEARM_GATEWAY_URL / LITEARM_DATA_URL.
DEFAULT_PLATFORM_URL = "http://localhost:3000"
DEFAULT_INFERENCE_URL = "http://127.0.0.1:8080"
DEFAULT_CHECKPOINT = ""

CREDENTIAL_KEYS = (
    "LITEARM_API_URL",
    "LITEARM_GATEWAY_URL",
    "LITEARM_DATA_URL",
    "LITEARM_API_KEY",
    "LITEARM_ASSISTANT_API_KEY",
)

VALID_SAFE_STOP = ("home", "hold", "off")
VALID_POLICY_BACKENDS = ("platform",)
BUILTIN_DRIVER_PLUGINS = ("fake",)


class ConfigError(Exception):
    """Invalid or missing station configuration."""


# Values this process exported itself; resolved_* must not treat them as user overrides.
_EXPORTED_ENV: dict[str, str] = {}


def _env_override(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value or value == _EXPORTED_ENV.get(name):
        return ""
    return value


def home_dir() -> Path:
    return Path(os.environ.get("LITEARM_HOME", "~/.litearm")).expanduser()


def default_station_path() -> Path:
    override = os.environ.get("LITEARM_STATION_CONFIG", "").strip()
    return Path(override).expanduser() if override else home_dir() / "station.yaml"


def default_credentials_path() -> Path:
    override = os.environ.get("LITEARM_CREDENTIALS", "").strip()
    return Path(override).expanduser() if override else home_dir() / "credentials"


def run_dir() -> Path:
    return home_dir() / "run"


# -- credentials ---------------------------------------------------------------


@dataclass
class Credentials:
    api_key: str = ""
    api_url: str = ""
    gateway_url: str = ""
    data_url: str = ""
    # Optional key for the GUI assistant's OpenAI-compatible model endpoint.
    assistant_api_key: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def resolved_api_url(self, station: "StationConfig | None" = None) -> str:
        if self.api_url:
            return self.api_url
        if station is not None and station.platform.api_url:
            return station.platform.api_url
        return _env_override("LITEARM_API_URL") or DEFAULT_PLATFORM_URL

    def resolved_gateway_url(self, station: "StationConfig | None" = None) -> str:
        if self.gateway_url:
            return self.gateway_url
        if station is not None and station.platform.gateway_url:
            return station.platform.gateway_url
        return _env_override("LITEARM_GATEWAY_URL") or self.resolved_api_url(station)

    def resolved_data_url(self, station: "StationConfig | None" = None) -> str:
        if self.data_url:
            return self.data_url
        if station is not None and station.platform.data_url:
            return station.platform.data_url
        return _env_override("LITEARM_DATA_URL") or self.resolved_gateway_url(station)

    def to_env(self) -> dict[str, str]:
        return {
            "LITEARM_API_URL": self.api_url,
            "LITEARM_GATEWAY_URL": self.gateway_url,
            "LITEARM_DATA_URL": self.data_url,
            "LITEARM_API_KEY": self.api_key,
            "LITEARM_ASSISTANT_API_KEY": self.assistant_api_key,
        }


def parse_credentials(text: str) -> Credentials:
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key in CREDENTIAL_KEYS:
            values[key] = value
    return Credentials(
        api_key=values.get("LITEARM_API_KEY", ""),
        api_url=values.get("LITEARM_API_URL", ""),
        gateway_url=values.get("LITEARM_GATEWAY_URL", ""),
        data_url=values.get("LITEARM_DATA_URL", ""),
        assistant_api_key=values.get("LITEARM_ASSISTANT_API_KEY", ""),
    )


def load_credentials(path: Path | None = None) -> Credentials:
    target = Path(path) if path is not None else default_credentials_path()
    if not target.exists():
        return Credentials()
    return parse_credentials(target.read_text(encoding="utf-8"))


def _atomic_write(path: Path, text: str, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
        path.chmod(mode)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_credentials(creds: Credentials, path: Path | None = None) -> Path:
    target = Path(path) if path is not None else default_credentials_path()
    env = creds.to_env()
    lines = [f"{key}={env[key]}" for key in CREDENTIAL_KEYS]
    _atomic_write(target, "\n".join(lines) + "\n", 0o600)
    return target


# -- station.yaml --------------------------------------------------------------


@dataclass
class PlatformConfig:
    api_url: str = ""
    gateway_url: str = ""
    data_url: str = ""


@dataclass
class RobotConfig:
    id: str = ""
    name: str = ""
    serial: str = ""
    model: str = ""
    embodiment: str = "litearm"
    firmware_version: str = ""
    sdk_version: str = ""


@dataclass
class StationSettings:
    control_hz: float = 50.0
    max_speed: float = 1.0
    heartbeat_interval_s: float = 2.0
    lease_ttl_s: float = 15.0
    heartbeat_timeout_s: float = 10.0
    watchdog_timeout_s: float = 0.5
    safe_stop: str = "home"
    # Generic optional low-pass smoothing applied by the core safety path.
    # 1.0 disables smoothing.
    control_ema_alpha: float = 1.0


@dataclass
class ArmConfig:
    port: str = ""
    # Home pose length is validated against the driver's actuation spec (at runtime)
    # or the registered embodiment description (at config-load time).
    home: list[float] = field(default_factory=lambda: [0.0] * 7)
    # Optional gripper home target (actuator name -> value).
    gripper_home: float | None = None
    # Legacy LiteArm plugin tuning; prefer driver.config for new configurations.
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    require_grip: bool = True
    set_paddle_payload: bool = True


@dataclass
class CameraConfig:
    device: str = ""
    role: str = "overhead"
    # "" auto-detects from device (V4L2 when a device exists, else fake); explicit
    # "v4l2"/"fake" select a built-in source; any other name resolves a driver
    # type provided by a registered driver package (see ``litearm_station.cameras``).
    type: str = ""
    width: int = 640
    height: int = 480
    # Optional plugin camera options (named scene camera or free-camera pose).
    scene_camera: str = ""
    lookat: list[float] | None = None
    distance: float | None = None
    azimuth: float | None = None
    elevation: float | None = None


@dataclass
class PolicyConfig:
    checkpoint: str = DEFAULT_CHECKPOINT
    backend: str = "platform"
    action_hz: float = 20.0
    execution_horizon: int = 30
    timeout_ms: int = 2000
    deadline_ms: float = 20.0
    retries: int = 0
    # Optional model contracts used by the generic control loop (B14).  ``observation_schema``
    # describes the observation vector parts; ``action_schema`` declares action part widths.
    observation_schema: dict[str, Any] | None = None
    action_schema: dict[str, Any] | None = None
    # DreamLabs-style body contract (state/action spans, video roles).  Used when the
    # model record from /v1/models carries no embodiment_config.
    embodiment_config: dict[str, Any] | None = None
    # Action-chunk starvation policy: hold -> decelerate -> safe stop after the chunk ends.
    chunk_hold_s: float = 0.2
    chunk_decelerate_s: float = 0.5
    chunk_timeout_s: float = 1.0
    # Video frames sent to the model: capture rate cap, freshness limit and role->camera map.
    camera_hz: float = 10.0
    video_max_age_s: float = 0.3
    video_roles: dict[str, str] = field(default_factory=dict)
    require_video_roles: list[str] = field(default_factory=list)
    # Observation frame window (DreamClient Window): frames kept per role and sampling rate.
    obs_window: int = 9
    obs_fps: float = 5.0
    # Async action-chunk prefetch and pacing (DreamClient Pacer refill_due / mode).
    async_prefetch: str = "auto"  # auto | on | off
    sync_above_ms: float = 700.0
    jpeg_quality: int = 80
    # Action space: joint (default) or eef (local FK/IK).
    action_space: str = "joint"
    prompt_hot_reload: bool = True
    # EEF conversion config: frame, rotation, absolute, tcp, ik.
    eef: dict[str, Any] = field(default_factory=dict)
    # Action semantics transform: part mapping, scale/offset/clip, delta/velocity, gripper.
    action_transform: dict[str, Any] | None = None
    # Phase 2: robot-side action postprocess moved from model-online (contract v2):
    # window mapping, EMA, slew (max_speed), and per-device level_offset.
    postprocess: dict[str, Any] | None = None


@dataclass
class LiveConfig:
    enabled: bool = False
    # Platform device id to announce; empty uses robot.id.
    robot_id: str = ""
    # Relay base URL (inference service); empty uses the credentials gateway URL.
    relay_url: str = ""
    # Camera names (keys of ``cameras``) to publish; empty publishes all configured cameras.
    cameras: list[str] = field(default_factory=list)
    # Capture/publish rate in frames per second.
    fps: int = 20
    # Checkpoint shown on the page; empty uses policy.checkpoint.
    model: str = ""
    # Default task shown on the page (and sent with Start when the viewer names none).
    prompt: str = ""
    face_blur: bool = False
    # True: the page shows the model the station runs and offers no model choice.
    model_fixed: bool = True


@dataclass
class AssistantConfig:
    # GUI chat module. Enabled by default: production derives the platform gateway URL and
    # uses the device token, so a station only needs `litearm auth login` + device binding.
    enabled: bool = True
    # Optional explicit OpenAI-compatible endpoint override (platform gateway or direct vendor).
    base_url: str = ""
    # Platform model alias; the platform maps it to the vendor model.
    model: str = "assistant-default"
    # Path appended to the existing gateway_url when base_url is empty.
    gateway_path: str = "/v1/assistant"
    # auto | platform | assistant
    credential: str = "auto"
    # Direct vendor access with LITEARM_ASSISTANT_API_KEY is development-only and off by default.
    allow_direct: bool = False
    max_steps: int = 8
    timeout_s: float = 60.0
    temperature: float = 0.2
    max_history_messages: int = 40
    max_history_chars: int = 12000


@dataclass
class PerceptionConfig:
    # Enabled perception state plugins (names in STATION_STATE_PROVIDER_REGISTRY).
    providers: list[str] = field(default_factory=list)
    # Per-provider options, e.g. observer: {camera: top}.
    config: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class DriverConfig:
    backend: str = "litearm"
    # Legacy selection: real | fake (plugin-specific modes live in driver.config).
    mode: str = "real"
    # Simulation drivers may pace to wall-clock time (needed for Live View).
    realtime: bool = False
    # Driver plugin name: built-in ``fake`` or a statically registered driver package
    # (e.g. ``litearm`` from packages/litearm-driver-litearm).  Empty keeps legacy
    # mode selection (fake -> fake, otherwise the litearm driver plugin).
    plugin: str = ""
    # Plugin-specific options; built-in drivers merge them over legacy fields.
    config: dict[str, Any] = field(default_factory=dict)


def resolve_driver_plugin(driver: DriverConfig) -> str:
    """Effective driver plugin name (new ``plugin`` field or legacy ``mode``)."""
    name = (driver.plugin or "").strip()
    if name:
        return name
    return "fake" if driver.mode == "fake" else "litearm"


@dataclass
class StationConfig:
    version: int = 1
    platform: PlatformConfig = field(default_factory=PlatformConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    station: StationSettings = field(default_factory=StationSettings)
    arms: dict[str, ArmConfig] = field(default_factory=dict)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    driver: DriverConfig = field(default_factory=DriverConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)

    def primary_arm(self) -> tuple[str, ArmConfig]:
        if not self.arms:
            return "follower_l", ArmConfig()
        name = sorted(self.arms)[0]
        return name, self.arms[name]

    def arm_names(self) -> list[str]:
        return list(self.arms.keys())


def _dataclass_from_mapping(cls, data: Any, section: str):
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise ConfigError(f"station.yaml: {section} must be a mapping")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data.keys()) - set(known.keys()))
    if unknown:
        raise ConfigError(f"station.yaml: unknown key(s) in {section}: {', '.join(unknown)}")
    return cls(**{key: data[key] for key in data if key in known})


def config_from_dict(data: Any) -> StationConfig:
    if data is None:
        return StationConfig()
    if not isinstance(data, Mapping):
        raise ConfigError("station.yaml must be a mapping")
    version = data.get("version", 1)
    if version != 1:
        raise ConfigError(f"station.yaml: unsupported version {version!r} (expected 1)")
    allowed = {
        "version", "platform", "robot", "station", "arms",
        "cameras", "policy", "live", "driver", "assistant", "perception",
    }
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ConfigError(f"station.yaml: unknown section(s): {', '.join(unknown)}")

    arms_raw = data.get("arms") or {}
    if not isinstance(arms_raw, Mapping):
        raise ConfigError("station.yaml: arms must be a mapping")
    arms = {
        str(name): _dataclass_from_mapping(ArmConfig, value, f"arms.{name}")
        for name, value in arms_raw.items()
    }

    cameras_raw = data.get("cameras") or {}
    if not isinstance(cameras_raw, Mapping):
        raise ConfigError("station.yaml: cameras must be a mapping")
    cameras = {
        str(name): _dataclass_from_mapping(CameraConfig, value, f"cameras.{name}")
        for name, value in cameras_raw.items()
    }

    cfg = StationConfig(
        version=1,
        platform=_dataclass_from_mapping(PlatformConfig, data.get("platform"), "platform"),
        robot=_dataclass_from_mapping(RobotConfig, data.get("robot"), "robot"),
        station=_dataclass_from_mapping(StationSettings, data.get("station"), "station"),
        arms=arms,
        cameras=cameras,
        policy=_dataclass_from_mapping(PolicyConfig, data.get("policy"), "policy"),
        live=_dataclass_from_mapping(LiveConfig, data.get("live"), "live"),
        driver=_dataclass_from_mapping(DriverConfig, data.get("driver"), "driver"),
        assistant=_dataclass_from_mapping(AssistantConfig, data.get("assistant"), "assistant"),
        perception=_dataclass_from_mapping(PerceptionConfig, data.get("perception"), "perception"),
    )
    validate_station_config(cfg)
    return cfg


def validate_station_config(cfg: StationConfig) -> None:
    st = cfg.station
    if not 0 < st.control_hz <= 500:
        raise ConfigError(f"station.control_hz must be in (0, 500], got {st.control_hz}")
    if not 0 < st.max_speed <= 1.0:
        raise ConfigError(f"station.max_speed must be in (0, 1.0] rad/s, got {st.max_speed}")
    if not 0 < st.control_ema_alpha <= 1.0:
        raise ConfigError(
            f"station.control_ema_alpha must be in (0, 1.0], got {st.control_ema_alpha}"
        )
    if st.safe_stop not in VALID_SAFE_STOP:
        raise ConfigError(f"station.safe_stop must be one of {VALID_SAFE_STOP}, got {st.safe_stop!r}")
    if st.lease_ttl_s <= 0:
        raise ConfigError("station.lease_ttl_s must be > 0")
    if st.lease_ttl_s < st.heartbeat_interval_s * 2:
        raise ConfigError("station.lease_ttl_s must be at least 2x station.heartbeat_interval_s")
    if st.heartbeat_interval_s <= 0 or st.heartbeat_timeout_s < st.heartbeat_interval_s:
        raise ConfigError("station heartbeat interval/timeout are inconsistent")
    if st.watchdog_timeout_s <= 0:
        raise ConfigError("station.watchdog_timeout_s must be > 0")
    if cfg.policy.backend not in VALID_POLICY_BACKENDS:
        raise ConfigError(
            f"policy.backend must be one of {VALID_POLICY_BACKENDS}, got {cfg.policy.backend!r}"
        )
    if not 0 < cfg.policy.action_hz <= 500:
        raise ConfigError("policy.action_hz must be in (0, 500]")
    for schema_name in ("observation_schema", "action_schema", "embodiment_config"):
        value = getattr(cfg.policy, schema_name)
        if value is not None and not isinstance(value, Mapping):
            raise ConfigError(f"policy.{schema_name} must be a mapping or null")
    for name in ("chunk_hold_s", "chunk_decelerate_s", "chunk_timeout_s"):
        value = getattr(cfg.policy, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ConfigError(f"policy.{name} must be a non-negative number")
    if cfg.policy.chunk_timeout_s < cfg.policy.chunk_hold_s + cfg.policy.chunk_decelerate_s:
        raise ConfigError("policy.chunk_timeout_s must be >= chunk_hold_s + chunk_decelerate_s")
    if not isinstance(cfg.policy.camera_hz, (int, float)) or isinstance(cfg.policy.camera_hz, bool) or not 0 < cfg.policy.camera_hz <= 120:
        raise ConfigError("policy.camera_hz must be in (0, 120]")
    if not isinstance(cfg.policy.video_max_age_s, (int, float)) or isinstance(cfg.policy.video_max_age_s, bool) or cfg.policy.video_max_age_s <= 0:
        raise ConfigError("policy.video_max_age_s must be > 0")
    if not isinstance(cfg.policy.video_roles, Mapping):
        raise ConfigError("policy.video_roles must be a mapping of video role -> camera name")
    for role, camera in cfg.policy.video_roles.items():
        if not isinstance(role, str) or not role or not isinstance(camera, str) or not camera:
            raise ConfigError("policy.video_roles keys and values must be non-empty strings")
        if camera not in cfg.cameras:
            raise ConfigError(
                f"policy.video_roles.{role} names unknown camera {camera!r}"
            )
    if not isinstance(cfg.policy.require_video_roles, (list, tuple)):
        raise ConfigError("policy.require_video_roles must be a list of video roles")
    for role in cfg.policy.require_video_roles:
        if not isinstance(role, str) or not role:
            raise ConfigError("policy.require_video_roles must list non-empty role names")
    validate_policy_extended_config(cfg.policy)
    validate_perception_config(cfg.perception)
    validate_postprocess_config(cfg.policy.postprocess)
    deprecated_fields = [
        name
        for name in ("observation_schema", "action_schema", "embodiment_config")
        if getattr(cfg.policy, name) is not None
    ]
    if deprecated_fields:
        warnings.warn(
            "policy."
            + "/".join(deprecated_fields)
            + " is deprecated and will be removed after one release cycle: the model contract "
            "(embodiment_config/action_schema) comes from the platform /v1/models response; "
            "keep local fixtures only for offline tests",
            DeprecationWarning,
            stacklevel=2,
        )
    for name, arm in cfg.arms.items():
        if (
            not isinstance(arm.home, (list, tuple))
            or len(arm.home) < 1
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in arm.home)
        ):
            raise ConfigError(f"arms.{name}.home must be a list of numbers")
        expected_home = expected_joint_count(cfg.robot.embodiment, len(arm.home))
        if len(arm.home) != expected_home:
            raise ConfigError(f"arms.{name}.home must be {expected_home} numbers")
    validate_driver_config(cfg.driver)
    for name, cam in cfg.cameras.items():
        validate_camera_config(cam, f"cameras.{name}")
    validate_live_config(cfg)
    validate_assistant_config(cfg)


def validate_assistant_config(cfg: StationConfig) -> None:
    ac = cfg.assistant
    if not isinstance(ac, AssistantConfig):
        raise ConfigError("assistant must be a mapping")
    if not isinstance(ac.enabled, bool):
        raise ConfigError("assistant.enabled must be a boolean")
    for name in ("base_url", "model", "gateway_path", "credential"):
        value = getattr(ac, name)
        if not isinstance(value, str):
            raise ConfigError(f"assistant.{name} must be a string")
    if not isinstance(ac.allow_direct, bool):
        raise ConfigError("assistant.allow_direct must be a boolean")
    if ac.credential.strip().lower() not in ("auto", "platform", "assistant"):
        raise ConfigError("assistant.credential must be auto, platform or assistant")
    if ac.allow_direct is False and ac.credential.strip().lower() == "assistant":
        raise ConfigError("assistant.credential='assistant' requires assistant.allow_direct: true")
    if ac.gateway_path.strip() and not ac.gateway_path.strip().startswith("/"):
        raise ConfigError("assistant.gateway_path must start with '/'")
    if ac.enabled:
        if not ac.model.strip():
            raise ConfigError("assistant.model is required when assistant.enabled is true")
        if ac.base_url.strip() and not ac.base_url.strip().startswith(("http://", "https://")):
            raise ConfigError("assistant.base_url must be an http(s) URL when set")
    if not isinstance(ac.max_steps, int) or isinstance(ac.max_steps, bool) or ac.max_steps < 1:
        raise ConfigError("assistant.max_steps must be an integer >= 1")
    if not isinstance(ac.timeout_s, (int, float)) or isinstance(ac.timeout_s, bool) or ac.timeout_s <= 0:
        raise ConfigError("assistant.timeout_s must be > 0")
    if not isinstance(ac.temperature, (int, float)) or isinstance(ac.temperature, bool) or not 0 <= ac.temperature <= 2:
        raise ConfigError("assistant.temperature must be in [0, 2]")
    if not isinstance(ac.max_history_messages, int) or isinstance(ac.max_history_messages, bool) or ac.max_history_messages < 1:
        raise ConfigError("assistant.max_history_messages must be an integer >= 1")
    if not isinstance(ac.max_history_chars, int) or isinstance(ac.max_history_chars, bool) or ac.max_history_chars < 1:
        raise ConfigError("assistant.max_history_chars must be an integer >= 1")


def postprocess_in_station_enabled() -> bool:
    raw = os.environ.get("POSTPROCESS_IN_STATION", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def validate_postprocess_config(post: Any) -> None:
    if post is None:
        return
    if not isinstance(post, Mapping):
        raise ConfigError("policy.postprocess must be a mapping or null")
    allowed = {"window", "ema_alpha", "max_speed", "level_offset"}
    unknown = sorted(set(post) - allowed)
    if unknown:
        raise ConfigError(f"policy.postprocess has unknown key(s): {', '.join(unknown)}")
    window = post.get("window")
    width: int | None = None
    if window is not None:
        if not isinstance(window, Mapping):
            raise ConfigError("policy.postprocess.window must be a mapping")
        if set(window) - {"ready", "span"} or "ready" not in window or "span" not in window:
            raise ConfigError("policy.postprocess.window needs only ready and span")
        ready = window.get("ready")
        span = window.get("span")
        for name, values in (("ready", ready), ("span", span)):
            if (
                not isinstance(values, (list, tuple))
                or not values
                or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                    for v in values
                )
            ):
                raise ConfigError(
                    f"policy.postprocess.window.{name} must be a non-empty list of finite numbers"
                )
        if len(ready) != len(span):
            raise ConfigError("policy.postprocess.window.ready and span must have the same length")
        if any(float(v) <= 0 for v in span):
            raise ConfigError("policy.postprocess.window.span values must be positive")
        width = len(ready)
    if "ema_alpha" in post:
        alpha = post.get("ema_alpha")
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not (0 < float(alpha) <= 1):
            raise ConfigError("policy.postprocess.ema_alpha must be in (0, 1]")
    if "max_speed" in post:
        speed = post.get("max_speed")
        if not isinstance(speed, (int, float)) or isinstance(speed, bool) or not (0 < float(speed) <= 5):
            raise ConfigError("policy.postprocess.max_speed must be in (0, 5]")
    if "level_offset" in post:
        offset = post.get("level_offset")
        if (
            not isinstance(offset, (list, tuple))
            or not offset
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                for v in offset
            )
        ):
            raise ConfigError("policy.postprocess.level_offset must be a non-empty list of finite numbers")
        if width is not None and len(offset) != width:
            raise ConfigError("policy.postprocess.level_offset length must match window.ready")


def validate_policy_extended_config(policy: PolicyConfig) -> None:
    if isinstance(policy.obs_window, bool) or not isinstance(policy.obs_window, int) or policy.obs_window < 1:
        raise ConfigError("policy.obs_window must be an integer >= 1")
    if (
        isinstance(policy.obs_fps, bool)
        or not isinstance(policy.obs_fps, (int, float))
        or not math.isfinite(float(policy.obs_fps))
        or float(policy.obs_fps) <= 0
    ):
        raise ConfigError("policy.obs_fps must be a positive finite number")
    if policy.async_prefetch not in ("auto", "on", "off"):
        raise ConfigError("policy.async_prefetch must be one of auto, on, off")
    if (
        isinstance(policy.sync_above_ms, bool)
        or not isinstance(policy.sync_above_ms, (int, float))
        or not math.isfinite(float(policy.sync_above_ms))
        or float(policy.sync_above_ms) <= 0
    ):
        raise ConfigError("policy.sync_above_ms must be a positive finite number")
    if isinstance(policy.jpeg_quality, bool) or not isinstance(policy.jpeg_quality, int) or not 1 <= policy.jpeg_quality <= 100:
        raise ConfigError("policy.jpeg_quality must be an integer in [1, 100]")
    if policy.action_space not in ("joint", "eef"):
        raise ConfigError("policy.action_space must be one of joint, eef")
    if not isinstance(policy.prompt_hot_reload, bool):
        raise ConfigError("policy.prompt_hot_reload must be a boolean")
    _validate_eef_config(policy.eef)
    _validate_action_transform_config(policy.action_transform)


def _validate_eef_config(eef: Any) -> None:
    if eef is None:
        return
    if not isinstance(eef, Mapping):
        raise ConfigError("policy.eef must be a mapping or null")
    unknown = sorted(set(eef) - {"frame", "rotation", "absolute", "tcp", "ik", "delta_rotation"})
    if unknown:
        raise ConfigError(f"policy.eef has unknown key(s): {', '.join(unknown)}")
    if "frame" in eef and (not isinstance(eef["frame"], str) or not eef["frame"].strip()):
        raise ConfigError("policy.eef.frame must be a non-empty string")
    if "rotation" in eef and eef["rotation"] not in ("rot6", "rotvec", "quat", "rpy"):
        raise ConfigError("policy.eef.rotation must be rot6, rotvec, quat or rpy")
    if "absolute" in eef and not isinstance(eef["absolute"], bool):
        raise ConfigError("policy.eef.absolute must be a boolean")
    if "delta_rotation" in eef and eef["delta_rotation"] not in ("base", "tool"):
        raise ConfigError("policy.eef.delta_rotation must be base or tool")
    tcp = eef.get("tcp")
    if tcp is not None:
        if not isinstance(tcp, Mapping) or set(tcp) - {"xyz", "rpy"}:
            raise ConfigError("policy.eef.tcp must be a mapping with xyz and rpy")
        for key in ("xyz", "rpy"):
            values = tcp.get(key, [0.0, 0.0, 0.0])
            if (
                not isinstance(values, (list, tuple))
                or len(values) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in values)
            ):
                raise ConfigError(f"policy.eef.tcp.{key} must be 3 finite numbers")
    ik = eef.get("ik")
    if ik is not None:
        if not isinstance(ik, Mapping) or set(ik) - {"max_joint_delta", "on_failure"}:
            raise ConfigError("policy.eef.ik supports max_joint_delta and on_failure")
        if "max_joint_delta" in ik and ik["max_joint_delta"] is not None:
            value = ik["max_joint_delta"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0:
                raise ConfigError("policy.eef.ik.max_joint_delta must be a positive number or null")
        if "on_failure" in ik and ik["on_failure"] not in ("stop", "hold"):
            raise ConfigError("policy.eef.ik.on_failure must be stop or hold")


def _validate_action_transform_config(cfg: Any) -> None:
    if cfg is None:
        return
    if not isinstance(cfg, Mapping):
        raise ConfigError("policy.action_transform must be a mapping or null")
    unknown = sorted(set(cfg) - {"mode", "parts"})
    if unknown:
        raise ConfigError(f"policy.action_transform has unknown key(s): {', '.join(unknown)}")
    mode = cfg.get("mode", "auto")
    if mode not in ("auto", "passthrough"):
        raise ConfigError("policy.action_transform.mode must be auto or passthrough")
    parts = cfg.get("parts")
    if parts is None:
        return
    if not isinstance(parts, Mapping):
        raise ConfigError("policy.action_transform.parts must be a mapping")
    allowed = {
        "kind", "mode", "scale", "offset", "clip", "convention", "binarize",
        "invert", "actuator", "actuators", "threshold", "actions", "delta",
    }
    for name, part in parts.items():
        if not isinstance(name, str) or not name or not isinstance(part, Mapping):
            raise ConfigError("policy.action_transform.parts entries must be named mappings")
        bad = sorted(set(part) - allowed)
        if bad:
            raise ConfigError(f"policy.action_transform.parts.{name} has unknown key(s): {', '.join(bad)}")
        if "mode" in part and part["mode"] not in ("absolute", "delta", "velocity"):
            raise ConfigError(f"policy.action_transform.parts.{name}.mode must be absolute, delta or velocity")
        for key in ("scale", "offset"):
            if key in part:
                value = part[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ConfigError(f"policy.action_transform.parts.{name}.{key} must be a finite number")
        if "clip" in part and part["clip"] is not None:
            clip = part["clip"]
            if (
                not isinstance(clip, (list, tuple))
                or len(clip) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in clip)
                or float(clip[0]) > float(clip[1])
            ):
                raise ConfigError(f"policy.action_transform.parts.{name}.clip must be [lo, hi] finite numbers")
        if "convention" in part and part["convention"] not in ("closed0_open1", "normalized", "raw"):
            raise ConfigError(
                f"policy.action_transform.parts.{name}.convention must be closed0_open1, normalized or raw"
            )
        for key in ("binarize", "invert"):
            if key in part and not isinstance(part[key], bool):
                raise ConfigError(f"policy.action_transform.parts.{name}.{key} must be a boolean")
        if "threshold" in part:
            value = part["threshold"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
                raise ConfigError(f"policy.action_transform.parts.{name}.threshold must be in [0, 1]")


def validate_perception_config(perception: Any) -> None:
    if not isinstance(perception, PerceptionConfig):
        raise ConfigError("perception must be a mapping")
    if not isinstance(perception.providers, (list, tuple)):
        raise ConfigError("perception.providers must be a list of provider names")
    for name in perception.providers:
        if not isinstance(name, str) or not name:
            raise ConfigError("perception.providers must list non-empty provider names")
    if not isinstance(perception.config, Mapping):
        raise ConfigError("perception.config must be a mapping")
    for name, value in perception.config.items():
        if not isinstance(name, str) or not isinstance(value, Mapping):
            raise ConfigError("perception.config must map provider names to option mappings")


# -- device calibration files and layered postprocess config ----------------------


def calibration_dir() -> Path:
    return home_dir() / "calibrations"


def calibration_path(device_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (device_id or "local"))
    return calibration_dir() / f"{safe}.yaml"


def calibration_digest(actuators: list[str] | tuple[str, ...], ready: Any, span: Any) -> str:
    import hashlib

    payload = {
        "actuators": [str(a) for a in actuators],
        "ready": [round(float(v), 9) for v in (ready or [])],
        "span": [round(float(v), 9) for v in (span or [])],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_calibration(device_id: str) -> dict[str, Any] | None:
    path = calibration_path(device_id)
    if not path.exists():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, Mapping) else None


def save_calibration(device_id: str, data: Mapping[str, Any]) -> Path:
    path = calibration_path(device_id)
    text = yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True, default_flow_style=False)
    _atomic_write(path, text, 0o600)
    return path


def delete_calibration(device_id: str) -> bool:
    path = calibration_path(device_id)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def postprocess_model_defaults(post: Any) -> dict[str, Any] | None:
    """Validates and returns the platform model's postprocess default block."""
    if post is None:
        return None
    try:
        validate_postprocess_config(post)
    except ConfigError:
        return None
    return dict(post)


def resolve_postprocess(
    cfg: StationConfig,
    *,
    actuators: Sequence[str] | None = None,
    limits: Sequence[Sequence[float]] | None = None,
    checkpoint: str | None = None,
    model_defaults: Mapping[str, Any] | None = None,
    device_id: str | None = None,
) -> dict[str, Any]:
    """Merges model defaults > station.yaml > device calibration (level_offset).

    Returns the effective postprocess block plus per-field sources, warnings and errors.
    """
    warnings: list[str] = []
    errors: list[str] = []
    station_post = cfg.policy.postprocess if isinstance(cfg.policy.postprocess, Mapping) else {}
    model_post = dict(model_defaults) if isinstance(model_defaults, Mapping) else {}
    model_post = postprocess_model_defaults(model_post) or {}
    station_post = dict(station_post)
    active = postprocess_in_station_enabled()
    effective: dict[str, Any] = {}
    sources: dict[str, str] = {}
    if active:
        for key in ("window", "ema_alpha", "max_speed", "level_offset"):
            if key in model_post:
                effective[key] = copy.deepcopy(model_post[key])
                sources[key] = "model_default"
        for key in ("window", "ema_alpha", "max_speed", "level_offset"):
            if key in station_post:
                effective[key] = copy.deepcopy(station_post[key])
                sources[key] = "station.yaml"
    cal_device = device_id if device_id is not None else (cfg.robot.id or cfg.robot.serial or "local")
    calibration = load_calibration(cal_device)
    calibration_valid = False
    invalid_reason = ""
    if calibration is not None and active:
        cal_bias = str(calibration.get("checkpoint") or "")
        current_cp = str(checkpoint if checkpoint is not None else cfg.policy.checkpoint or "")
        cal_actuators = [str(a) for a in (calibration.get("actuators") or [])]
        window = effective.get("window") if isinstance(effective.get("window"), Mapping) else {}
        digest = calibration_digest(
            actuators if actuators is not None else cal_actuators,
            window.get("ready") or [],
            window.get("span") or [],
        ) if window else ""
        if cal_bias and current_cp and cal_bias != current_cp:
            invalid_reason = f"calibration checkpoint {cal_bias!r} != {current_cp!r}"
        elif actuators is not None and cal_actuators and cal_actuators != [str(a) for a in actuators]:
            invalid_reason = "actuator list changed since calibration"
        elif calibration.get("ready_span_digest") and digest and calibration.get("ready_span_digest") != digest:
            invalid_reason = "window ready/span changed since calibration"
        elif calibration.get("level_offset") is not None:
            calibration_valid = True
        else:
            invalid_reason = "calibration has no level_offset"
        if calibration_valid:
            offset = calibration.get("level_offset")
            effective["level_offset"] = [float(v) for v in offset]
            sources["level_offset"] = "device_calibration"
        elif invalid_reason:
            warnings.append(f"device calibration ignored: {invalid_reason}; recalibrate")
    elif calibration is not None and not active:
        warnings.append("POSTPROCESS_IN_STATION is off; device calibration ignored")

    window = effective.get("window")
    width: int | None = None
    if isinstance(window, Mapping):
        ready = list(window.get("ready") or [])
        span = list(window.get("span") or [])
        width = len(ready)
        if actuators is not None and width != len(actuators):
            errors.append(
                f"postprocess window width {width} does not match actuator count {len(actuators)}"
            )
        if limits is not None and width == len(limits):
            try:
                arr_ready = [float(v) for v in ready]
                arr_span = [float(v) for v in span]
                for i, (r, s) in enumerate(zip(arr_ready, arr_span)):
                    lo, hi = float(limits[i][0]), float(limits[i][1])
                    if r - s < lo - 1e-9 or r + s > hi + 1e-9:
                        name = actuators[i] if actuators is not None and i < len(actuators) else f"actuator{i}"
                        warnings.append(
                            f"postprocess ready±span for {name} [{r - s:.4f}, {r + s:.4f}] exceeds "
                            f"controller limits [{lo:.4f}, {hi:.4f}]; controller limits still apply"
                        )
            except (TypeError, ValueError):
                pass
    offset = effective.get("level_offset")
    if isinstance(offset, (list, tuple)) and offset:
        off_width = len(offset)
        expected = width if width is not None else (len(actuators) if actuators is not None else None)
        if actuators is not None and off_width != len(actuators):
            errors.append(
                f"postprocess level_offset length {off_width} does not match actuator count {len(actuators)}"
            )
        elif expected is not None and off_width != expected:
            errors.append(
                f"postprocess level_offset length {off_width} does not match width {expected}"
            )
    return {
        "enabled": active,
        "effective": effective,
        "sources": sources,
        "model_defaults": model_post or None,
        "station": station_post or None,
        "calibration": calibration,
        "calibration_valid": calibration_valid,
        "calibration_invalid_reason": invalid_reason,
        "calibrated_at": (calibration or {}).get("calibrated_at"),
        "calibration_stddev": (calibration or {}).get("stddev"),
        "warnings": warnings,
        "errors": errors,
        "checkpoint": checkpoint if checkpoint is not None else cfg.policy.checkpoint,
    }


def expected_joint_count(embodiment: str | None, fallback: int = 7) -> int:
    """Joint count from the registered embodiment description (no hard-coded table)."""
    key = (embodiment or "").strip()
    if not key:
        return max(1, int(fallback))
    try:
        from .embodiment import resolve_embodiment

        return int(resolve_embodiment(key, joint_count=max(1, int(fallback))).joint_count)
    except Exception:  # noqa: BLE001 - unknown embodiment falls back to the given width
        return max(1, int(fallback))


def validate_driver_config(driver: DriverConfig) -> None:
    if not isinstance(driver.backend, str) or not driver.backend.strip():
        raise ConfigError("driver.backend must be a non-empty string")
    if not isinstance(driver.mode, str):
        raise ConfigError("driver.mode must be a string")
    if not isinstance(driver.realtime, bool):
        raise ConfigError("driver.realtime must be a boolean")
    if not isinstance(driver.plugin, str):
        raise ConfigError("driver.plugin must be a string")
    if not isinstance(driver.config, Mapping):
        raise ConfigError("driver.config must be a mapping")


def validate_camera_config(cam: CameraConfig, label: str) -> None:
    if not isinstance(cam.type, str):
        raise ConfigError(f"{label}.type must be a string")
    if not isinstance(cam.width, int) or not 0 < cam.width <= 4096:
        raise ConfigError(f"{label}.width must be an integer in (0, 4096]")
    if not isinstance(cam.height, int) or not 0 < cam.height <= 4096:
        raise ConfigError(f"{label}.height must be an integer in (0, 4096]")
    if cam.lookat is not None:
        if not isinstance(cam.lookat, (list, tuple)) or len(cam.lookat) != 3 or not all(
            isinstance(v, (int, float)) for v in cam.lookat
        ):
            raise ConfigError(f"{label}.lookat must be 3 numbers")


def validate_live_config(cfg: StationConfig) -> None:
    live = cfg.live
    for name in ("enabled", "face_blur", "model_fixed"):
        if not isinstance(getattr(live, name), bool):
            raise ConfigError(f"live.{name} must be a boolean")
    for name in ("robot_id", "relay_url", "model", "prompt"):
        if not isinstance(getattr(live, name), str):
            raise ConfigError(f"live.{name} must be a string")
    if not isinstance(live.fps, int) or isinstance(live.fps, bool) or not 1 <= live.fps <= 60:
        raise ConfigError("live.fps must be an integer in [1, 60]")
    if not isinstance(cfg.policy.checkpoint, str):
        raise ConfigError("policy.checkpoint must be a string")
    if not live.model_fixed:
        # Viewers may pick a model at Start; a Start without a selection keeps the
        # configured model, so a fallback checkpoint must always be resolvable.
        fallback = live.model.strip() or cfg.policy.checkpoint.strip()
        if not fallback:
            raise ConfigError(
                "live.model_fixed=false needs a fallback model: set live.model or policy.checkpoint"
            )
        if len(fallback) > 128:
            raise ConfigError("live fallback checkpoint must be at most 128 characters")
    if not isinstance(live.cameras, (list, tuple)):
        raise ConfigError("live.cameras must be a list of camera names")
    seen: set[str] = set()
    for name in live.cameras:
        if not isinstance(name, str) or not name:
            raise ConfigError("live.cameras must list camera names")
        if name in seen:
            raise ConfigError(f"live.cameras lists {name!r} twice")
        seen.add(name)
        if name not in cfg.cameras:
            raise ConfigError(f"live.cameras names unknown camera {name!r}")
        if name == "pose":
            raise ConfigError("live.cameras may not be 'pose'")


def _dump_dataclass(obj) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        out[f.name] = value
    return out


def config_to_dict(cfg: StationConfig) -> dict[str, Any]:
    return {
        "version": cfg.version,
        "platform": _dump_dataclass(cfg.platform),
        "robot": _dump_dataclass(cfg.robot),
        "station": _dump_dataclass(cfg.station),
        "arms": {name: _dump_dataclass(arm) for name, arm in cfg.arms.items()},
        "cameras": {name: _dump_dataclass(cam) for name, cam in cfg.cameras.items()},
        "policy": _dump_dataclass(cfg.policy),
        "live": _dump_dataclass(cfg.live),
        "driver": _dump_dataclass(cfg.driver),
        "assistant": _dump_dataclass(cfg.assistant),
        "perception": _dump_dataclass(cfg.perception),
    }


def load_station_config(path: Path | None = None) -> StationConfig:
    target = Path(path) if path is not None else default_station_path()
    if not target.exists():
        return StationConfig()
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"station.yaml is not valid YAML: {exc}") from exc
    return config_from_dict(data)


def save_station_config(cfg: StationConfig, path: Path | None = None) -> Path:
    validate_station_config(cfg)
    target = Path(path) if path is not None else default_station_path()
    text = yaml.safe_dump(
        config_to_dict(cfg),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    _atomic_write(target, text, 0o600)
    return target


def video_role_map(cfg: StationConfig) -> dict[str, str]:
    """Effective ``video.<role> -> camera name`` mapping (explicit or role/name match)."""
    mapping: dict[str, str] = {}
    for role, name in (cfg.policy.video_roles or {}).items():
        if name in cfg.cameras:
            mapping[str(role)] = str(name)
    for name, cam in cfg.cameras.items():
        role = (getattr(cam, "role", "") or "").strip()
        if role and role not in mapping:
            mapping[role] = name
        if name not in mapping:
            mapping[name] = name
    return mapping


def capabilities(cfg: StationConfig) -> dict[str, Any]:
    """Capability snapshot sent on register and heartbeat.

    Runtime-only entries (``actuators``, ``observation_parts``) are filled in by
    the service once the driver and state resolver are open.
    """
    cameras = list(cfg.cameras.keys())
    caps: dict[str, Any] = {
        "embodiment": cfg.robot.embodiment,
        "cameras": cameras,
        "driver": cfg.driver.backend,
        "driver_mode": cfg.driver.mode,
        "driver_plugin": resolve_driver_plugin(cfg.driver),
        "station_version": STATION_VERSION,
        "actuators": [],
        "observation_parts": {},
        "video_roles": video_role_map(cfg),
        "camera_sources": {
            name: {
                "role": getattr(cam, "role", "") or "",
                "type": getattr(cam, "type", "") or "",
                "device": getattr(cam, "device", "") or "",
            }
            for name, cam in cfg.cameras.items()
        },
    }
    if cfg.policy.checkpoint:
        caps["policy_checkpoint"] = cfg.policy.checkpoint
    caps["live"] = bool(cfg.live.enabled)
    # Live View shows the model/action-space selector only for stations that opt in.
    caps["model_fixed"] = bool(cfg.live.model_fixed)
    caps["supports_model_selection"] = not bool(cfg.live.model_fixed)
    return caps


def resolve_urls(creds: Credentials, cfg: StationConfig | None = None) -> dict[str, str]:
    """Single source of truth for control-plane / gateway / data-plane URLs.

    ``DREAM_API_URL`` is the inference gateway URL (the DreamLabs client resolves
    ``/v1/models``, ``/v1/get_action`` and Live View from it), never the Next.js
    control plane.
    """
    return {
        "api_url": creds.resolved_api_url(cfg),
        "gateway_url": creds.resolved_gateway_url(cfg),
        "data_url": creds.resolved_data_url(cfg),
    }


def build_policy_settings(cfg: StationConfig, creds: Credentials):
    """Build the inference ``Settings`` from station config + credentials."""
    from .settings import Settings

    urls = resolve_urls(creds, cfg)
    api_url = urls["api_url"]
    gateway = urls["gateway_url"]
    data = urls["data_url"]
    # The DreamLabs client resolves /v1/models and the Live View link from DREAM_API_URL;
    # in this deployment both live on the inference gateway (same host as /v1/get_action).
    return Settings(
        gateway_url=gateway,
        platform_url=gateway,
        data_url=data,
        api_key=creds.api_key,
        checkpoint=cfg.policy.checkpoint,
        action_hz=cfg.policy.action_hz,
        execution_horizon=cfg.policy.execution_horizon,
        timeout_ms=cfg.policy.timeout_ms,
        retries=cfg.policy.retries,
        deadline_ms=cfg.policy.deadline_ms,
        obs_window=cfg.policy.obs_window,
        obs_fps=cfg.policy.obs_fps,
        async_prefetch=cfg.policy.async_prefetch,
        sync_above_ms=cfg.policy.sync_above_ms,
        jpeg_quality=cfg.policy.jpeg_quality,
    )


def apply_credentials_to_env(creds: Credentials, cfg: StationConfig | None = None) -> None:
    """Export LITEARM_* and DREAM_* variables for child processes and the policy client."""
    urls = resolve_urls(creds, cfg)
    api_url = urls["api_url"]
    gateway = urls["gateway_url"]
    data = urls["data_url"]
    os.environ["LITEARM_API_URL"] = api_url
    os.environ["LITEARM_GATEWAY_URL"] = gateway
    os.environ["LITEARM_DATA_URL"] = data
    _EXPORTED_ENV.update(
        {"LITEARM_API_URL": api_url, "LITEARM_GATEWAY_URL": gateway, "LITEARM_DATA_URL": data}
    )
    if creds.api_key:
        os.environ["LITEARM_API_KEY"] = creds.api_key
        os.environ["DREAM_API_KEY"] = creds.api_key
    os.environ["DREAM_API_URL"] = gateway
    os.environ["DREAM_GATEWAY_URL"] = gateway
    os.environ["DREAM_DATA_URL"] = data
