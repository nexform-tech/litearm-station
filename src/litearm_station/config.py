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


class ConfigError(Exception):
    """Invalid or missing station configuration."""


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
        return os.environ.get("LITEARM_API_URL", "").strip() or DEFAULT_PLATFORM_URL

    def resolved_gateway_url(self, station: "StationConfig | None" = None) -> str:
        if self.gateway_url:
            return self.gateway_url
        if station is not None and station.platform.gateway_url:
            return station.platform.gateway_url
        return (
            os.environ.get("LITEARM_GATEWAY_URL", "").strip()
            or self.resolved_api_url(station)
        )

    def resolved_data_url(self, station: "StationConfig | None" = None) -> str:
        if self.data_url:
            return self.data_url
        if station is not None and station.platform.data_url:
            return station.platform.data_url
        return os.environ.get("LITEARM_DATA_URL", "").strip() or self.resolved_gateway_url(station)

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


@dataclass
class LiveConfig:
    enabled: bool = False
    face_blur: bool = False


@dataclass
class DriverConfig:
    backend: str = "litearm"
    mode: str = "real"  # real | mujoco | fake
    project_dir: str = ""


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
    for name, arm in cfg.arms.items():
        if len(arm.home) != 7 or not all(isinstance(v, (int, float)) for v in arm.home):
            raise ConfigError(f"arms.{name}.home must be 7 numbers")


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
        "station_version": STATION_VERSION,
    }
    if cfg.policy.checkpoint:
        caps["policy_checkpoint"] = cfg.policy.checkpoint
    return caps


def build_policy_settings(cfg: StationConfig, creds: Credentials):
    """Build the inference ``Settings`` from station config + credentials."""
    from .settings import Settings

    api_url = creds.resolved_api_url(cfg)
    gateway = creds.resolved_gateway_url(cfg)
    data = creds.resolved_data_url(cfg)
    return Settings(
        gateway_url=gateway,
        platform_url=api_url,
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
    if creds.api_key:
        os.environ["LITEARM_API_KEY"] = creds.api_key
        os.environ["DREAM_API_KEY"] = creds.api_key
    os.environ["DREAM_API_URL"] = api_url
    os.environ["DREAM_GATEWAY_URL"] = gateway
    os.environ["DREAM_DATA_URL"] = data
