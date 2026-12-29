"""Station config (``~/.litearm/station.yaml``) and credentials (``~/.litearm/credentials``).

Paths are resolved from the environment so tests and multiple stations can use
separate homes without code changes:

* ``LITEARM_HOME`` — default ``~/.litearm``
* ``LITEARM_STATION_CONFIG`` — overrides ``$LITEARM_HOME/station.yaml``
* ``LITEARM_CREDENTIALS`` — overrides ``$LITEARM_HOME/credentials``
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

STATION_VERSION = "0.1.0"

# Dev-loopback defaults only; real deployments set these in credentials/station.yaml
# or through LITEARM_API_URL / LITEARM_GATEWAY_URL / LITEARM_DATA_URL.
DEFAULT_PLATFORM_URL = "http://localhost:3000"
DEFAULT_INFERENCE_URL = "http://127.0.0.1:8080"
DEFAULT_CHECKPOINT = "local/litearm-pingpong-v3-7750"

CREDENTIAL_KEYS = (
    "LITEARM_API_URL",
    "LITEARM_GATEWAY_URL",
    "LITEARM_DATA_URL",
    "LITEARM_API_KEY",
)

VALID_SAFE_STOP = ("home", "hold", "off")
VALID_POLICY_BACKENDS = ("platform", "local")
VALID_DRIVER_MODES = ("real", "mujoco", "fake")
BUILTIN_DRIVER_PLUGINS = ("fake",)
VALID_CAMERA_TYPES = ("", "v4l2", "fake", "mujoco")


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
    embodiment: str = "litearm-pingpong"
    firmware_version: str = ""
    sdk_version: str = ""


@dataclass
class StationSettings:
    control_hz: float = 50.0
    max_speed: float = 1.0
    action_scale: float = 0.85
    ema_alpha: float = 0.3
    bounce_span: list[float] | None = None
    heartbeat_interval_s: float = 2.0
    lease_ttl_s: float = 15.0
    heartbeat_timeout_s: float = 10.0
    watchdog_timeout_s: float = 0.5
    safe_stop: str = "home"
    ready_center: list[float] | None = None
    # Ball toss on Start/Reset (drivers that simulate the ball): height above the paddle
    # center and optional initial velocity in m/s.
    ball_drop_height_m: float = 0.25
    ball_drop_velocity: list[float] | None = None


@dataclass
class ArmConfig:
    port: str = ""
    home: list[float] = field(default_factory=lambda: [0.0] * 7)
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    require_grip: bool = True
    set_paddle_payload: bool = True


@dataclass
class CameraConfig:
    device: str = ""
    role: str = "overhead"
    # "" auto-detects from device (V4L2 when a device exists, else fake); explicit
    # "v4l2", "fake" or "mujoco" selects a source.
    type: str = ""
    width: int = 640
    height: int = 480
    # MuJoCo source: render a named scene camera, or a free camera when lookat/distance/
    # azimuth/elevation are all given.
    scene_camera: str = ""
    lookat: list[float] | None = None
    distance: float | None = None
    azimuth: float | None = None
    elevation: float | None = None


@dataclass
class PolicyConfig:
    checkpoint: str = DEFAULT_CHECKPOINT
    backend: str = "platform"
    action_hz: float = 50.0
    execution_horizon: int = 1
    timeout_ms: int = 2000
    deadline_ms: float = 20.0
    retries: int = 2
    npz_path: str = ""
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
class DriverConfig:
    backend: str = "litearm"
    # Legacy selection: real | mujoco | fake.  Ignored when ``plugin`` is set.
    mode: str = "real"
    project_dir: str = ""
    # MuJoCo: pace simulation to wall-clock time (needed for Live View).
    realtime: bool = False
    # Driver plugin name: built-in ``fake`` or an installed ``litearm_station.drivers``
    # entry point (e.g. ``litearm`` from litearm-driver-litearm).  Empty keeps legacy
    # mode selection (fake -> fake, real/mujoco -> litearm plugin).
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
        "cameras", "policy", "live", "driver",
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
    )
    validate_station_config(cfg)
    return cfg


def validate_station_config(cfg: StationConfig) -> None:
    st = cfg.station
    if not 0 < st.control_hz <= 500:
        raise ConfigError(f"station.control_hz must be in (0, 500], got {st.control_hz}")
    if not 0 < st.max_speed <= 1.0:
        raise ConfigError(f"station.max_speed must be in (0, 1.0] rad/s, got {st.max_speed}")
    if not 0 < st.action_scale <= 1.0:
        raise ConfigError(f"station.action_scale must be in (0, 1.0], got {st.action_scale}")
    if not 0 < st.ema_alpha <= 1.0:
        raise ConfigError(f"station.ema_alpha must be in (0, 1.0], got {st.ema_alpha}")
    if st.safe_stop not in VALID_SAFE_STOP:
        raise ConfigError(f"station.safe_stop must be one of {VALID_SAFE_STOP}, got {st.safe_stop!r}")
    if st.bounce_span is not None:
        if len(st.bounce_span) != 7 or any(float(v) <= 0 for v in st.bounce_span):
            raise ConfigError("station.bounce_span must be 7 positive numbers")
    if st.ready_center is not None:
        if len(st.ready_center) != 3 or not all(isinstance(v, (int, float)) for v in st.ready_center):
            raise ConfigError("station.ready_center must be 3 numbers")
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
    if not isinstance(cfg.station.ball_drop_height_m, (int, float)) or cfg.station.ball_drop_height_m < 0:
        raise ConfigError("station.ball_drop_height_m must be a non-negative number")
    if cfg.station.ball_drop_velocity is not None:
        if len(cfg.station.ball_drop_velocity) != 3 or not all(
            isinstance(v, (int, float)) for v in cfg.station.ball_drop_velocity
        ):
            raise ConfigError("station.ball_drop_velocity must be 3 numbers")
    expected_home = expected_joint_count(cfg.robot.embodiment)
    for name, arm in cfg.arms.items():
        if len(arm.home) != expected_home or not all(isinstance(v, (int, float)) for v in arm.home):
            raise ConfigError(f"arms.{name}.home must be {expected_home} numbers")
    validate_driver_config(cfg.driver)
    for name, cam in cfg.cameras.items():
        validate_camera_config(cam, f"cameras.{name}")
    validate_live_config(cfg)


EMBODIMENT_JOINT_COUNTS = {
    "litearm-pingpong": 7,
    "litearm": 7,
    "fake-7dof": 7,
    "generic-7dof": 7,
    "so101": 6,
    "so101-sim": 6,
}


def expected_joint_count(embodiment: str | None) -> int:
    return EMBODIMENT_JOINT_COUNTS.get((embodiment or "").strip(), 7)


def validate_driver_config(driver: DriverConfig) -> None:
    if not isinstance(driver.backend, str) or not driver.backend.strip():
        raise ConfigError("driver.backend must be a non-empty string")
    if not isinstance(driver.mode, str):
        raise ConfigError("driver.mode must be a string")
    if not isinstance(driver.project_dir, str):
        raise ConfigError("driver.project_dir must be a string")
    if not isinstance(driver.realtime, bool):
        raise ConfigError("driver.realtime must be a boolean")
    if not isinstance(driver.plugin, str):
        raise ConfigError("driver.plugin must be a string")
    if not isinstance(driver.config, Mapping):
        raise ConfigError("driver.config must be a mapping")
    plugin = driver.plugin.strip()
    if not plugin:
        # Legacy station.yaml: driver.mode is an enum.
        if driver.mode not in VALID_DRIVER_MODES:
            raise ConfigError(
                f"driver.mode must be one of {VALID_DRIVER_MODES}, got {driver.mode!r}"
            )
        return
    if plugin in ("litearm", "mujoco"):
        default_mode = "mujoco" if plugin == "mujoco" else driver.mode
        mode = driver.config.get("mode", default_mode)
        if mode not in ("real", "mujoco"):
            raise ConfigError(
                f"driver.config.mode must be 'real' or 'mujoco' for plugin {plugin!r}, got {mode!r}"
            )


def validate_camera_config(cam: CameraConfig, label: str) -> None:
    if cam.type not in VALID_CAMERA_TYPES:
        raise ConfigError(f"{label}.type must be one of {VALID_CAMERA_TYPES}, got {cam.type!r}")
    if not isinstance(cam.width, int) or not 0 < cam.width <= 4096:
        raise ConfigError(f"{label}.width must be an integer in (0, 4096]")
    if not isinstance(cam.height, int) or not 0 < cam.height <= 4096:
        raise ConfigError(f"{label}.height must be an integer in (0, 4096]")
    if cam.type == "mujoco" and not cam.scene_camera:
        missing = [
            field_name
            for field_name in ("lookat", "distance", "azimuth", "elevation")
            if getattr(cam, field_name) is None
        ]
        if missing:
            raise ConfigError(
                f"{label} (type=mujoco) needs scene_camera or a free camera: set {', '.join(missing)}"
            )
        if not isinstance(cam.lookat, (list, tuple)) or len(cam.lookat) != 3:
            raise ConfigError(f"{label}.lookat must be 3 numbers")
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


def capabilities(cfg: StationConfig) -> dict[str, Any]:
    """Capability snapshot sent on register and heartbeat."""
    cameras = list(cfg.cameras.keys())
    caps: dict[str, Any] = {
        "embodiment": cfg.robot.embodiment,
        "cameras": cameras,
        "driver": cfg.driver.backend,
        "driver_mode": cfg.driver.mode,
        "driver_plugin": resolve_driver_plugin(cfg.driver),
        "station_version": STATION_VERSION,
    }
    if cfg.policy.checkpoint:
        caps["policy_checkpoint"] = cfg.policy.checkpoint
    caps["live"] = bool(cfg.live.enabled)
    # Live View shows the model/action-space selector only for stations that opt in.
    caps["model_fixed"] = bool(cfg.live.model_fixed)
    caps["supports_model_selection"] = not bool(cfg.live.model_fixed)
    return caps


def build_policy_settings(cfg: StationConfig, creds: Credentials):
    """Build the inference ``Settings`` from station config + credentials."""
    from .settings import Settings

    api_url = creds.resolved_api_url(cfg)
    gateway = creds.resolved_gateway_url(cfg)
    data = creds.resolved_data_url(cfg)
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
    )


def apply_credentials_to_env(creds: Credentials, cfg: StationConfig | None = None) -> None:
    """Export LITEARM_* and DREAM_* variables for child processes and the policy client."""
    api_url = creds.resolved_api_url(cfg)
    gateway = creds.resolved_gateway_url(cfg)
    data = creds.resolved_data_url(cfg)
    os.environ["LITEARM_API_URL"] = api_url
    os.environ["LITEARM_GATEWAY_URL"] = gateway
    os.environ["LITEARM_DATA_URL"] = data
    _EXPORTED_ENV.update(
        {"LITEARM_API_URL": api_url, "LITEARM_GATEWAY_URL": gateway, "LITEARM_DATA_URL": data}
    )
    if creds.api_key:
        os.environ["LITEARM_API_KEY"] = creds.api_key
        os.environ["DREAM_API_KEY"] = creds.api_key
    os.environ["DREAM_API_URL"] = api_url
    os.environ["DREAM_GATEWAY_URL"] = gateway
    os.environ["DREAM_DATA_URL"] = data
