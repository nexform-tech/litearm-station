from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

from litearm_station.config import (
    ArmConfig,
    CameraConfig,
    ConfigError,
    Credentials,
    StationConfig,
    build_policy_settings,
    capabilities,
    config_from_dict,
    config_to_dict,
    load_credentials,
    load_station_config,
    save_credentials,
    save_station_config,
)
from litearm_station.discovery import discover_cameras, discover_serial_ports


class ConfigTest(unittest.TestCase):
    def test_credentials_round_trip_with_600_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "credentials"
            creds = Credentials(
                api_key="lta_test_key",
                api_url="https://platform.example.com",
                gateway_url="https://infer.example.com",
                data_url="https://data.example.com",
            )
            save_credentials(creds, path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            loaded = load_credentials(path)
            self.assertEqual(loaded, creds)
            self.assertIn("LITEARM_API_KEY=lta_test_key", path.read_text())

    def test_missing_credentials_file_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            creds = load_credentials(Path(raw) / "nope")
            self.assertFalse(creds.configured)
            self.assertEqual(creds.resolved_api_url(), "http://localhost:3000")

    def test_station_yaml_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "station.yaml"
            cfg = StationConfig()
            cfg.robot.serial = "LA4-A-001"
            cfg.robot.name = "LiteArm A"
            cfg.robot.id = "dev_abc"
            cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.0] * 7)
            cfg.cameras["overhead"] = CameraConfig(device="/dev/video0", role="overhead")
            cfg.station.bounce_span = [0.1, 0.2, 0.16, 0.15, 0.1, 0.1, 0.16]
            save_station_config(cfg, path)
            loaded = load_station_config(path)
            self.assertEqual(loaded.robot.id, "dev_abc")
            self.assertEqual(loaded.arms["follower_l"].port, "/dev/ttyACM0")
            self.assertEqual(loaded.cameras["overhead"].role, "overhead")
            self.assertEqual(loaded.station.bounce_span, [0.1, 0.2, 0.16, 0.15, 0.1, 0.1, 0.16])
            self.assertEqual(config_to_dict(loaded)["version"], 1)

    def test_validation_rejects_unsafe_values(self) -> None:
        bad_speed = config_to_dict(StationConfig())
        bad_speed["station"]["max_speed"] = 2.0
        with self.assertRaises(ConfigError):
            config_from_dict(bad_speed)

        bad_version = config_to_dict(StationConfig())
        bad_version["version"] = 2
        with self.assertRaises(ConfigError):
            config_from_dict(bad_version)

        bad_home = config_to_dict(StationConfig())
        bad_home["arms"] = {"follower_l": {"home": [0.0, 0.0]}}
        with self.assertRaises(ConfigError):
            config_from_dict(bad_home)

        bad_ttl = config_to_dict(StationConfig())
        bad_ttl["station"]["lease_ttl_s"] = 1.0
        bad_ttl["station"]["heartbeat_interval_s"] = 2.0
        with self.assertRaises(ConfigError):
            config_from_dict(bad_ttl)

        unknown = config_to_dict(StationConfig())
        unknown["mystery"] = {}
        with self.assertRaises(ConfigError):
            config_from_dict(unknown)

    def test_capabilities_and_policy_settings(self) -> None:
        cfg = StationConfig()
        cfg.robot.serial = "LA4-A-001"
        cfg.cameras["overhead"] = CameraConfig(device="/dev/video0", role="overhead")
        cfg.cameras["wrist_l"] = CameraConfig(device="/dev/video2", role="wrist_l")
        caps = capabilities(cfg)
        self.assertEqual(caps["embodiment"], "litearm-pingpong")
        self.assertEqual(caps["cameras"], ["overhead", "wrist_l"])
        self.assertEqual(caps["driver"], "litearm")
        self.assertEqual(caps["station_version"], "0.1.0")

        creds = Credentials(
            api_key="lta_key",
            api_url="https://platform.example.com",
            gateway_url="https://infer.example.com",
        )
        settings = build_policy_settings(cfg, creds)
        self.assertEqual(settings.api_key, "lta_key")
        # DreamClient resolves /v1/models and Live View from platform_url (DREAM_API_URL),
        # which in this deployment is the same inference gateway as /v1/get_action.
        self.assertEqual(settings.platform_url, "https://infer.example.com")
        self.assertEqual(settings.gateway_url, "https://infer.example.com")
        self.assertEqual(settings.checkpoint, cfg.policy.checkpoint)

    def test_env_overrides_home_paths(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            old = {k: os.environ.get(k) for k in ("LITEARM_HOME", "LITEARM_STATION_CONFIG")}
            os.environ["LITEARM_HOME"] = raw
            os.environ.pop("LITEARM_STATION_CONFIG", None)
            try:
                from litearm_station.config import default_credentials_path, default_station_path

                self.assertEqual(default_station_path(), Path(raw) / "station.yaml")
                self.assertEqual(default_credentials_path(), Path(raw) / "credentials")
            finally:
                for key, value in old.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    def test_discovery_uses_globs(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            (base / "ttyACM0").touch()
            (base / "video0").touch()
            self.assertEqual(
                discover_serial_ports(["ttyACM*"], base=base),
                [str(base / "ttyACM0")],
            )
            self.assertEqual(
                discover_cameras(["video*"], base=base),
                [str(base / "video0")],
            )


if __name__ == "__main__":
    unittest.main()
