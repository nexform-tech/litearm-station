"""LiteArm client upper-computer (station) package."""

from .config import (
    ConfigError,
    Credentials,
    StationConfig,
    default_credentials_path,
    default_station_path,
    load_credentials,
    load_station_config,
    save_credentials,
    save_station_config,
)
from .platform_client import PlatformApiError, PlatformClient

__version__ = "0.1.0"

__all__ = [
    "ConfigError",
    "Credentials",
    "PlatformApiError",
    "PlatformClient",
    "StationConfig",
    "__version__",
    "default_credentials_path",
    "default_station_path",
    "load_credentials",
    "load_station_config",
    "save_credentials",
    "save_station_config",
]
