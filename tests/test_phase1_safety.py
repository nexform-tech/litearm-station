"""Phase 1 P0-3/P1-1: retry classification, safe stop, contract extras, URL resolution."""

from __future__ import annotations

import json
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import numpy as np

from litearm_station.config import (
    Credentials,
    StationConfig,
    apply_credentials_to_env,
    build_policy_settings,
    resolve_urls,
)
from litearm_station.contract import ContractResolver
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.policy_client import (
    ContractSession,
    PolicyFatal,
    PolicyUnavailable,
)
from litearm_station.settings import Settings
from litearm_station.station.controller import ControlConfig, StationController, StationState
from litearm_station.station.live import LiveViewBridge
from litearm_station.station.state import StateResolver
from litearm_station.station.tasks import EmbodimentTask

READY = np.zeros(7)


def _dream_namespace(script):
    class DreamError(Exception):
        pass

    class DreamTimeout(DreamError, TimeoutError):
        pass

    class DreamProtocolError(DreamError):
        pass

    class DreamServerError(DreamError):
        def __init__(self, message="refused", *, reason="", retryable=False, retry_after_s=None, code="DA-5000"):
            super().__init__(message)
            self.reason = reason
            self.retryable = retryable
            self.retry_after_s = retry_after_s
            self.code = code

    class DreamAuthError(DreamServerError):
        def __init__(self, message="auth"):
            super().__init__(message, reason="unknown_key", retryable=False, code="DA-1000")

    class DreamBadRequest(DreamServerError):
        def __init__(self, message="bad"):
            super().__init__(message, reason="malformed", retryable=False, code="DA-4000")

    class DreamSessionExpired(DreamServerError):
        def __init__(self, message="expired"):
            super().__init__(message, reason="expired", retryable=False, code="DA-0001")

    state = {"calls": 0, "opened": []}

    class DreamClient:
        def __init__(self, *, api_key):
            self.closed = False

        def get_models(self):
            return [
                types.SimpleNamespace(
                    id="local/model",
                    servable=True,
                    embodiment="litearm",
                    embodiment_config={
                        "state": {"arm_q": [0, 7]},
                        "action": {"joint": [0, 7]},
                        "video": {},
                    },
                )
            ]

        def policy(self, config):
            state["opened"].append(dict(config))

        def set_observation(self, frames, observation, *, timestamp=None):
            return None

        def get_action(self):
            state["calls"] += 1
            item = script[min(state["calls"] - 1, len(script) - 1)]
            if isinstance(item, BaseException):
                raise item
            return item

        def reset_episode(self):
            return None

        def close(self):
            self.closed = True

    ns = types.SimpleNamespace(
        DreamError=DreamError,
        DreamTimeout=DreamTimeout,
        DreamProtocolError=DreamProtocolError,
        DreamServerError=DreamServerError,
        DreamAuthError=DreamAuthError,
        DreamBadRequest=DreamBadRequest,
        DreamSessionExpired=DreamSessionExpired,
        DreamClient=DreamClient,
    )
    return ns, state, DreamTimeout, DreamProtocolError, DreamServerError, DreamAuthError, DreamSessionExpired


def _session(script, *, retries=0):
    ns, state, timeout_cls, protocol_cls, server_cls, auth_cls, expired_cls = _dream_namespace(script)
    settings = Settings(api_key="lta_key", checkpoint="local/model", retries=retries)
    with mock.patch("litearm_station.policy_client._settings.ensure_dream_importable"), \
            mock.patch.dict(sys.modules, {"dream": ns}), \
            mock.patch("litearm_station.policy_client._fetch_contract_extras", return_value={}):
        policy = ContractSession(settings, READY).open()
    policy._dream = ns
    return policy, state, timeout_cls, protocol_cls, server_cls, auth_cls, expired_cls


class RetryClassificationTest(unittest.TestCase):
    def test_timeout_is_not_retried_and_result_unknown(self) -> None:
        policy, _, timeout_cls, _, _, _, _ = _session([], retries=2)
        policy._client.get_action = mock.Mock(side_effect=timeout_cls("t"))
        with self.assertRaises(PolicyUnavailable) as caught:
            policy._get_action_with_retry()
        self.assertTrue(caught.exception.result_unknown)
        self.assertEqual(policy._client.get_action.call_count, 1)
        self.assertEqual(policy.stats.retries, 0)

    def test_protocol_error_is_not_retried_and_result_unknown(self) -> None:
        _ = _dream_namespace([])
        policy, _, _, protocol_cls, _, _, _ = _session([], retries=2)
        policy._client.get_action = mock.Mock(side_effect=protocol_cls("lost"))
        with self.assertRaises(PolicyUnavailable) as caught:
            policy._get_action_with_retry()
        self.assertTrue(caught.exception.result_unknown)
        self.assertEqual(policy._client.get_action.call_count, 1)

    def test_retryable_server_refusal_is_retried_then_succeeds(self) -> None:
        policy, _, _, _, server_cls, _, _ = _session([], retries=2)
        refusal = server_cls("warming", reason="pool_warming", retryable=True, retry_after_s=0.001)
        policy._client.get_action = mock.Mock(side_effect=[refusal, {"per_key": {"action.joint": [[0.1] * 7]}}])
        reply = policy._get_action_with_retry()
        self.assertEqual(reply["per_key"]["action.joint"][0][0], 0.1)
        self.assertEqual(policy._client.get_action.call_count, 2)
        self.assertEqual(policy.stats.retries, 1)

    def test_retryable_server_refusal_without_retries_is_known_not_executed(self) -> None:
        policy, _, _, _, server_cls, _, _ = _session([], retries=0)
        refusal = server_cls("limited", reason="rate_limited", retryable=True, retry_after_s=0.001)
        policy._client.get_action = mock.Mock(side_effect=refusal)
        with self.assertRaises(PolicyUnavailable) as caught:
            policy._get_action_with_retry()
        self.assertFalse(caught.exception.result_unknown)
        self.assertEqual(policy._client.get_action.call_count, 1)

    def test_auth_error_and_non_retryable_server_error_are_fatal(self) -> None:
        policy, _, _, _, server_cls, auth_cls, _ = _session([], retries=2)
        policy._client.get_action = mock.Mock(side_effect=auth_cls("bad key"))
        with self.assertRaises(PolicyFatal):
            policy._get_action_with_retry()
        self.assertEqual(policy._client.get_action.call_count, 1)
        policy._client.get_action = mock.Mock(
            side_effect=server_cls("boom", reason="internal", retryable=False)
        )
        with self.assertRaises(PolicyFatal):
            policy._get_action_with_retry()
        self.assertEqual(policy._client.get_action.call_count, 1)

    def test_session_expired_retries_at_most_once(self) -> None:
        policy, _, _, _, _, _, expired_cls = _session([], retries=0)
        policy._client.get_action = mock.Mock(
            side_effect=[expired_cls("replaced"), {"per_key": {"action.joint": [[0.2] * 7]}}]
        )
        reply = policy._get_action_with_retry()
        self.assertEqual(reply["per_key"]["action.joint"][0][0], 0.2)
        self.assertEqual(policy._client.get_action.call_count, 2)

        policy._client.get_action = mock.Mock(side_effect=expired_cls("replaced again"))
        with self.assertRaises(PolicyUnavailable) as caught:
            policy._get_action_with_retry()
        self.assertTrue(caught.exception.result_unknown)
        self.assertEqual(policy._client.get_action.call_count, 2)


class SafeStopOnResultUnknownTest(unittest.TestCase):
    def test_timeout_enters_safe_stop_without_second_call_and_resets_session(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.8, q0=READY)
        driver.open()
        state = {"calls": 0, "resets": 0}

        class Policy:
            action_hz = 50.0
            action_space = "joint"

            def __call__(self, obs):
                state["calls"] += 1
                raise PolicyUnavailable("timeout", result_unknown=True)

            def reset_episode(self):
                state["resets"] += 1

        task = EmbodimentTask(7, [("arm_q", 0, 7), ("arm_dq", 7, 14)])
        cfg = ControlConfig(control_hz=50.0, max_speed=0.5, max_policy_starve=5)
        ctrl = StationController(driver, READY, cfg, policy=Policy(), clock=lambda: 1.0, task=task)
        ctrl.start()
        res = ctrl.tick(READY, np.zeros(7), now=1.02)
        self.assertEqual(state["calls"], 1, "timeout must not be retried")
        self.assertEqual(ctrl.state, StationState.SAFE_STOP)
        self.assertTrue(res.result_unknown)
        self.assertEqual(state["resets"], 1)
        self.assertIn("result unknown", ctrl.reason)
        driver.close()


class ContractExtrasAndPreflightTest(unittest.TestCase):
    def test_preflight_reports_required_capability_and_fix_hint(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.8, q0=READY)
        driver.open()
        resolver = StateResolver(driver)
        contract = ContractResolver(StationConfig(), driver, resolver, actuation_spec=driver.actuation_spec())
        policy = types.SimpleNamespace(required_capabilities=["ball_state"])
        result = contract.preflight(
            policy,
            embodiment_config={
                "state": {"arm_q": [0, 7], "arm_dq": [7, 14], "ball_pos": [14, 17], "ball_vel": [17, 20]},
                "action": {"joint": [0, 7]},
                "video": {},
            },
        )
        self.assertFalse(result.ok)
        joined = "; ".join(result.errors)
        self.assertIn("ball_pos", joined)
        self.assertIn("ball_vel", joined)
        self.assertIn("required_capabilities: ball_state", joined)
        self.assertIn("plugin", joined)
        driver.close()


class _FakeDreamGateway:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.lock = threading.Lock()
        self.counter = 0
        state = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def _send(self, payload: dict) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                if self.path.split("?")[0] == "/v1/models":
                    self._send(
                        [
                            {
                                "id": "local/model",
                                "owner": "public",
                                "base_model": "local/model",
                                "embodiment": "litearm",
                                "servable": True,
                                "created_at": None,
                                "cameras": [],
                                "embodiment_config": {
                                    "state": {"arm_q": [0, 7]},
                                    "action": {"joint": [0, 7]},
                                    "video": {"dummy": "observation.images.dummy"},
                                },
                                "parts_withheld": False,
                                "action_hz": 25.0,
                                "required_capabilities": ["ball_state"],
                            }
                        ]
                    )
                    return
                self._send({"error": "not found"})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                with state.lock:
                    state.requests.append((self.path, body))
                    if body.get("session_id") is None:
                        state.counter += 1
                        session_id = f"ses_upstream_{state.counter}"
                        code = "DA-0001"
                        reason = "new"
                    else:
                        session_id = body["session_id"]
                        code = "DA-0000"
                        reason = "ok"
                self._send(
                    {
                        "status": {
                            "code": code,
                            "name": "OK" if code == "DA-0000" else "CREATED",
                            "reason": reason,
                            "retryable": False,
                        },
                        "session_id": session_id,
                        "actions": {"per_key": {"action.joint": [[0.25] * 7]}},
                    }
                )

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class DreamClientSessionAdoptionTest(unittest.TestCase):
    def test_two_dream_clients_adopt_distinct_sessions_and_contract_extras(self) -> None:
        from litearm_station.settings import ensure_dream_importable

        try:
            ensure_dream_importable()
            import dream  # noqa: F401
        except ImportError:
            self.skipTest("dreamlabs-client not installed; set LITEARM_DREAM_CLIENT_PATH to run")
        gateway = _FakeDreamGateway()
        try:
            settings = Settings(
                gateway_url=gateway.base,
                platform_url=gateway.base,
                data_url=gateway.base,
                api_key="lta_test_key",
                checkpoint="local/model",
                action_hz=50.0,
                dummy_frame_key="video.dummy",
            )
            first = ContractSession(settings, READY).open()
            second = ContractSession(settings, READY).open()
            try:
                self.assertEqual(first.action_hz, 25.0)
                self.assertEqual(first.required_capabilities, ["ball_state"])
                self.assertEqual(second.action_hz, 25.0)
                first(np.zeros(7))
                second(np.zeros(7))
                first_session = first.dream_client.session_id
                second_session = second.dream_client.session_id
                self.assertIsNotNone(first_session)
                self.assertIsNotNone(second_session)
                self.assertNotEqual(first_session, second_session)
                self.assertTrue(first_session.startswith("ses_"))
                self.assertTrue(second_session.startswith("ses_"))
                acts = [body for path, body in gateway.requests if path == "/v1/get_action"]
                self.assertEqual(acts[0]["session_id"], None)
                self.assertEqual(acts[1]["session_id"], None)
            finally:
                first.close()
                second.close()
        finally:
            gateway.stop()


class DemoCoreFixtureTest(unittest.TestCase):
    def test_demo_core_contract_passes_preflight_with_core_body_parts_only(self) -> None:
        import hashlib
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        raw = (root / "contracts" / "fixture-demo-core.info.json").read_text(encoding="utf-8")
        self.assertEqual(
            hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            "03b69e9c81a4882d909339f1d277f5547bd09605563620c1732875230c440fe2",
        )
        import json

        info = json.loads(raw)
        driver = FakeArmDriver(max_joint_speed=0.8, q0=READY)
        driver.open()
        resolver = StateResolver(driver)
        contract = ContractResolver(
            StationConfig(), driver, resolver, actuation_spec=driver.actuation_spec()
        )
        policy = types.SimpleNamespace(required_capabilities=info["required_capabilities"])
        result = contract.preflight(
            policy,
            embodiment_config=info["embodiment_config"],
            action_hz=info["action_hz"],
        )
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.missing_parts, [])
        driver.close()


class LeaseGuardTest(unittest.TestCase):
    def test_live_bridge_rejects_control_without_lease(self) -> None:
        cfg = StationConfig()
        creds = Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080")
        commands: list[str] = []
        allowed = {"value": False}
        bridge = LiveViewBridge(
            cfg,
            creds,
            command_handler=lambda command, **_: (commands.append(command) or {"ok": True, "state": "idle"}),
            lease_guard=lambda: allowed["value"],
        )
        for event in ("start", "end", "home", "reset", "prompt"):
            result = bridge._on_event(types.SimpleNamespace(value=event))
            self.assertFalse(result["ok"])
            self.assertEqual(result["message"], "lease not held")
        self.assertEqual(commands, [])
        allowed["value"] = True
        self.assertEqual(bridge._on_event(types.SimpleNamespace(value="home")), {"state": "idle"})
        self.assertEqual(commands, ["home"])


class UrlResolutionTest(unittest.TestCase):
    def test_dream_api_url_matches_gateway_in_both_entries(self) -> None:
        creds = Credentials(
            api_key="lta_key",
            api_url="http://platform.test:3000",
            gateway_url="http://gateway.test:8080",
            data_url="http://data.test:8081",
        )
        cfg = StationConfig()
        urls = resolve_urls(creds, cfg)
        self.assertEqual(urls["gateway_url"], "http://gateway.test:8080")
        settings = build_policy_settings(cfg, creds)
        self.assertEqual(settings.platform_url, urls["gateway_url"])
        self.assertEqual(settings.gateway_url, urls["gateway_url"])
        with mock.patch.dict("os.environ", {}, clear=False):
            apply_credentials_to_env(creds, cfg)
            import os

            self.assertEqual(os.environ["DREAM_API_URL"], urls["gateway_url"])
            self.assertEqual(os.environ["DREAM_GATEWAY_URL"], urls["gateway_url"])
            self.assertEqual(os.environ["LITEARM_API_URL"], urls["api_url"])


if __name__ == "__main__":
    unittest.main()
