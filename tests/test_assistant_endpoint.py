"""Station assistant endpoint/key resolution (platform gateway vs direct vendor)."""

from __future__ import annotations

import unittest

from litearm_station.assistant.endpoint import resolve_endpoint
from litearm_station.assistant.service import create_assistant_service
from litearm_station.config import AssistantConfig, Credentials, StationConfig


class _Station:
    def __init__(self, cfg: StationConfig, creds: Credentials) -> None:
        self.cfg = cfg
        self.creds = creds

    def snapshot(self):  # pragma: no cover - not used by resolution
        return {"platform": {"device_id": "dev_1"}}


def _cfg(**assistant) -> StationConfig:
    cfg = StationConfig()
    cfg.assistant = AssistantConfig(**assistant)
    return cfg


class EndpointResolutionTest(unittest.TestCase):
    def test_platform_mode_derives_gateway_url_and_device_key(self) -> None:
        cfg = _cfg()
        creds = Credentials(api_key="lta_dev_token", api_url="https://platform.example.com")
        ep = resolve_endpoint(cfg, creds, env={})
        self.assertEqual(ep.base_url, "https://platform.example.com/v1/assistant")
        self.assertEqual(ep.api_key, "lta_dev_token")
        self.assertEqual(ep.mode, "platform")
        self.assertEqual(ep.source, "derived")
        self.assertEqual(ep.reason, "")

    def test_explicit_gateway_url_and_gateway_path_override(self) -> None:
        cfg = _cfg(gateway_path="/custom/assistant")
        creds = Credentials(api_key="lta_dev", gateway_url="https://gw.example.com/")
        ep = resolve_endpoint(cfg, creds, env={})
        self.assertEqual(ep.base_url, "https://gw.example.com/custom/assistant")

        cfg2 = _cfg(base_url="https://explicit.example.com/v1/assistant")
        ep2 = resolve_endpoint(cfg2, Credentials(api_key="lta_dev", gateway_url="https://gw.example.com"), env={})
        self.assertEqual(ep2.base_url, "https://explicit.example.com/v1/assistant")
        self.assertEqual(ep2.source, "explicit")
        self.assertEqual(ep2.mode, "platform")
        self.assertEqual(ep2.api_key, "lta_dev")

    def test_env_url_beats_derived_gateway(self) -> None:
        cfg = _cfg()
        creds = Credentials(api_key="lta_dev", gateway_url="https://gw.example.com")
        ep = resolve_endpoint(cfg, creds, env={"LITEARM_ASSISTANT_URL": "https://env.example.com/v1/assistant"})
        self.assertEqual(ep.base_url, "https://env.example.com/v1/assistant")
        self.assertEqual(ep.source, "env")
        self.assertEqual(ep.mode, "platform")

    def test_direct_mode_requires_allow_direct(self) -> None:
        cfg = _cfg(base_url="https://api.deepseek.com/v1")
        creds = Credentials(api_key="lta_dev", assistant_api_key="sk-vendor")
        # allow_direct defaults to false: the vendor key must not be used.
        blocked = resolve_endpoint(cfg, creds, env={})
        self.assertEqual(blocked.mode, "platform")
        self.assertEqual(blocked.api_key, "lta_dev")

        cfg.assistant.allow_direct = True
        direct = resolve_endpoint(cfg, creds, env={})
        self.assertEqual(direct.mode, "direct")
        self.assertEqual(direct.api_key, "sk-vendor")

        # explicit credential=platform never reads the direct key
        cfg.assistant.credential = "platform"
        platform = resolve_endpoint(cfg, creds, env={})
        self.assertEqual(platform.mode, "platform")
        self.assertEqual(platform.api_key, "lta_dev")

    def test_credential_assistant_requires_allow_direct(self) -> None:
        cfg = _cfg(base_url="https://api.deepseek.com/v1", credential="assistant", allow_direct=False)
        ep = resolve_endpoint(cfg, Credentials(assistant_api_key="sk-vendor"), env={})
        self.assertEqual(ep.reason, "direct_disabled")

        cfg.assistant.allow_direct = True
        ep = resolve_endpoint(cfg, Credentials(assistant_api_key="sk-vendor"), env={})
        self.assertEqual(ep.mode, "direct")
        self.assertEqual(ep.reason, "")

    def test_missing_key_and_env_fallbacks(self) -> None:
        cfg = _cfg()
        ep = resolve_endpoint(cfg, Credentials(api_url="https://platform.example.com"), env={})
        self.assertEqual(ep.reason, "api_key_missing")

        ep_env = resolve_endpoint(
            cfg,
            Credentials(api_url="https://platform.example.com"),
            env={"LITEARM_API_KEY": "lta_env"},
        )
        self.assertEqual(ep_env.api_key, "lta_env")
        self.assertEqual(ep_env.reason, "")

    def test_factory_meta_reports_platform_mode(self) -> None:
        cfg = _cfg()
        creds = Credentials(api_key="lta_dev_token", api_url="https://platform.example.com")
        station = _Station(cfg, creds)
        service = create_assistant_service(station)
        meta = service.meta()
        self.assertTrue(meta["enabled"])
        self.assertTrue(meta["configured"])
        self.assertEqual(meta["mode"], "platform")
        self.assertEqual(meta["model"], "assistant-default")
        self.assertEqual(meta["reason"], "")

    def test_factory_falls_back_without_key(self) -> None:
        cfg = _cfg()
        station = _Station(cfg, Credentials())
        service = create_assistant_service(station)
        meta = service.meta()
        self.assertTrue(meta["enabled"])
        self.assertFalse(meta["configured"])
        self.assertEqual(meta["reason"], "api_key_missing")


if __name__ == "__main__":
    unittest.main()
