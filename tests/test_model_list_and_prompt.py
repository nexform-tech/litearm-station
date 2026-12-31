from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from litearm_station.config import ArmConfig, CameraConfig, Credentials, StationConfig, load_station_config, save_station_config
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.policy_client import ContractSession, trained_input_warnings
from litearm_station.settings import Settings
from litearm_station.station.live import LiveViewBridge

READY = [0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0]
CONFIG = {
    "state": {"arm_q": [0, 7], "arm_dq": [7, 14]},
    "action": {"joint": [0, 7]},
    "video": {"top": "observation.images.top"},
}
EEF_CONFIG = {
    "state": {"arm_q": [0, 7], "arm_dq": [7, 14]},
    "action": {"right_eef_xyz": [0, 3], "right_eef_rot6": [3, 9], "right_grip": [9, 10]},
    "video": {},
}


def make_cfg() -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.embodiment = "litearm"
    cfg.driver.mode = "fake"
    cfg.arms["follower_l"] = ArmConfig(home=list(READY))
    cfg.cameras["top"] = CameraConfig(type="fake", role="top")
    cfg.policy.checkpoint = "m_ok"
    return cfg


def model(id, *, embodiment="litearm", servable=True, config=CONFIG, owner="mine"):
    return types.SimpleNamespace(
        id=id,
        owner=owner,
        base_model=id,
        embodiment=embodiment,
        servable=servable,
        embodiment_config=config,
        cameras=["top"],
    )


class ModelListTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg = make_cfg()
        self.svc = StationService(
            self.cfg,
            Credentials(api_key="lta_key", api_url="https://platform.test"),
            cfg_path=self.tmp / "station.yaml",
            creds_path=self.tmp / "credentials",
            driver=FakeArmDriver(max_joint_speed=0.5, q0=np.asarray(READY)),
            policy_factory=lambda: (lambda obs: np.zeros(7)),
            local=True,
            live_enabled=False,
            log_dir=self.tmp / "logs",
        )

    def tearDown(self) -> None:
        self.svc.shutdown()
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def test_compatibility_filter_reasons_cache_and_refresh(self) -> None:
        records = [
            model("m_ok"),
            model("m_other", embodiment="so101"),
            model("m_not_servable", servable=False),
            model(
                "m_bad_width",
                config={
                    "state": {"arm_q": [0, 7], "arm_dq": [7, 14]},
                    "action": {"joint": [0, 6]},
                    "video": {},
                },
            ),
            model("m_eef", config=EEF_CONFIG),
        ]
        calls = {"n": 0}

        def fake_list():
            calls["n"] += 1
            return records

        self.svc._list_dream_models = fake_list  # type: ignore[method-assign]
        res = self.svc.list_models()
        self.assertTrue(res["ok"])
        ids = [m["id"] for m in res["models"]]
        self.assertEqual(ids, ["m_ok", "m_bad_width", "m_eef"])
        by_id = {m["id"]: m for m in res["models"]}
        self.assertTrue(by_id["m_ok"]["compatible"])
        self.assertTrue(by_id["m_ok"]["current"])
        self.assertEqual(by_id["m_ok"]["action_space"], "joint")
        self.assertEqual(by_id["m_ok"]["cameras"][0]["role"], "top")
        self.assertTrue(by_id["m_ok"]["cameras"][0]["configured"])
        self.assertFalse(by_id["m_bad_width"]["compatible"])
        self.assertTrue(any("width" in r for r in by_id["m_bad_width"]["reasons"]))
        self.assertEqual(by_id["m_eef"]["action_space"], "eef")
        self.assertFalse(by_id["m_eef"]["compatible"])
        self.assertTrue(any("pose IK" in r for r in by_id["m_eef"]["reasons"]))
        self.assertEqual(calls["n"], 1)
        res2 = self.svc.list_models()
        self.assertEqual(calls["n"], 1, "results must be cached for 30s")
        all_res = self.svc.list_models(include_all=True)
        self.assertEqual(len(all_res["models"]), 5)
        all_by_id = {m["id"]: m for m in all_res["models"]}
        self.assertFalse(all_by_id["m_other"]["current"])
        self.assertTrue(any("embodiment" in r for r in all_by_id["m_other"]["reasons"]))
        self.assertTrue(any("servable" in r for r in all_by_id["m_not_servable"]["reasons"]))
        self.svc.list_models(refresh=True)
        self.assertEqual(calls["n"], 2)

    def test_auth_failure_structured_error(self) -> None:
        class DreamAuthError(Exception):
            pass

        def fail():
            raise DreamAuthError("key refused")

        self.svc._list_dream_models = fail  # type: ignore[method-assign]
        res = self.svc.list_models()
        self.assertFalse(res["ok"])
        self.assertEqual(res["models"], [])
        self.assertEqual(res["error"]["type"], "auth")
        self.assertIn("key refused", res["error"]["message"])

    def test_models_http_endpoint(self) -> None:
        try:
            from fastapi.testclient import TestClient
        except Exception:  # pragma: no cover
            self.skipTest("fastapi/httpx not installed")
        self.svc._list_dream_models = lambda: [model("m_ok"), model("m_other", embodiment="so101")]  # type: ignore[method-assign]
        from litearm_station.gui.server import create_app

        app = create_app(self.svc, ui_dir=self.tmp / "no-ui")
        with TestClient(app, base_url="http://127.0.0.1:8765") as http:
            res = http.get("/api/models")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["ok"])
            self.assertEqual([m["id"] for m in body["models"]], ["m_ok"])
            all_body = http.get("/api/models?all=true").json()
            self.assertEqual(len(all_body["models"]), 2)


class CliModelsListTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg_path = self.tmp / "station.yaml"
        self.creds_path = self.tmp / "credentials"
        save_station_config(make_cfg(), self.cfg_path)
        self.creds_path.write_text("LITEARM_API_KEY=lta_key\n", encoding="utf-8")

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def test_models_list_cli_json_and_all(self) -> None:
        import contextlib
        import io

        from litearm_station.cli import main as cli_main

        records = [model("m_ok"), model("m_other", embodiment="so101"), model("m_dead", servable=False)]
        out = io.StringIO()
        with mock.patch(
            "litearm_station.gui.service.StationService._list_dream_models",
            lambda self: records,
        ), contextlib.redirect_stdout(out):
            code = cli_main([
                "--config", str(self.cfg_path),
                "--credentials", str(self.creds_path),
                "models", "list", "--json",
            ])
        self.assertEqual(code, 0)
        import json

        body = json.loads(out.getvalue())
        self.assertTrue(body["ok"])
        self.assertEqual([m["id"] for m in body["models"]], ["m_ok"])
        out = io.StringIO()
        with mock.patch(
            "litearm_station.gui.service.StationService._list_dream_models",
            lambda self: records,
        ), contextlib.redirect_stdout(out):
            code = cli_main([
                "--config", str(self.cfg_path),
                "--credentials", str(self.creds_path),
                "models", "list", "--all",
            ])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("m_ok", text)
        self.assertIn("m_other", text)
        self.assertIn("m_dead", text)
        self.assertIn("incompatible", text)


class PromptHotReloadTest(unittest.TestCase):
    def _session(self, prompt_provider=None):
        state = {"observations": [], "opened": []}

        class DreamError(Exception):
            pass

        class DreamClient:
            def __init__(self, *, api_key):
                pass

            def get_models(self):
                return [
                    types.SimpleNamespace(
                        id="local/model",
                        servable=True,
                        embodiment="litearm",
                        embodiment_config=CONFIG,
                    )
                ]

            def policy(self, config):
                state["opened"].append(dict(config))

            def set_observation(self, frames, observation, *, timestamp=None):
                state["observations"].append((frames, dict(observation), timestamp))

            def get_action(self):
                return {"per_key": {"action.joint": [[0.0] * 7]}}

            def reset_episode(self):
                pass

            def close(self):
                pass

        ns = types.SimpleNamespace(DreamError=DreamError, DreamClient=DreamClient)
        settings = Settings(api_key="lta_key", checkpoint="local/model")
        with mock.patch.dict(sys.modules, {"dream": ns}), \
                mock.patch("litearm_station.policy_client.fetch_contract_extras", return_value={}):
            session = ContractSession(
                settings,
                np.zeros(7),
                actuation_spec=tuple(FakeArmDriver().actuation_spec()),
                action_width=7,
                prompt="initial",
                prompt_provider=prompt_provider,
            ).open()
        return session, state

    def test_prompt_provider_is_read_per_request_and_set_task_updates(self) -> None:
        current = {"text": "task one"}
        session, state = self._session(prompt_provider=lambda: current["text"])
        obs = np.zeros(14)
        self.assertEqual(session.obs_to_parts(obs)["prompt"], "task one")
        current["text"] = "task two"
        self.assertEqual(session.obs_to_parts(obs)["prompt"], "task two")
        session.observe(obs, timestamp=0.0)
        session(obs)
        self.assertEqual(state["observations"][0][1]["prompt"], "task two")
        session.set_task("task three")
        self.assertEqual(session.prompt, "task three")
        session.observe(obs, timestamp=0.1)
        self.assertEqual(state["observations"][1][1]["prompt"], "task three")
        session.close()

    def test_live_prompt_hot_reload_with_handler_does_not_stop(self) -> None:
        cfg = StationConfig()
        cfg.robot.id = "dev_1"
        cfg.cameras["top"] = CameraConfig(device="", role="top", type="fake")
        cfg.live.enabled = True
        cfg.live.prompt = "old"
        cfg.live.fps = 50

        class Client:
            prompt = None
            linked = True

            def register_callback(self, callback, **kwargs):
                self.callback = callback

            def stats(self):
                return {"linked": True, "streams": [], "reconnects": 0, "errors": 0, "dropped_frames": {}}

            def stream(self, obs, status, **kwargs):
                pass

            def get_prompt(self):
                return self.prompt

            def close(self):
                pass

        class Camera:
            def open(self):
                pass

            def read_rgb(self):
                return np.zeros((2, 2, 3), dtype=np.uint8)

            def close(self):
                pass

        commands = []
        prompts = []
        client = Client()
        bridge = LiveViewBridge(
            cfg,
            Credentials(api_key="lta_key", gateway_url="http://127.0.0.1:8080"),
            command_handler=lambda command: (commands.append(command) or {"ok": True, "state": "idle"}),
            client_factory=lambda *a, **k: client,
            cameras={"top": Camera()},
            prompt_handler=lambda prompt: (prompts.append(prompt) or True),
        )
        bridge.update_robot(status="running", joints=[0.0] * 7)
        bridge._client = client
        client.prompt = "new task"
        self.assertEqual(bridge._on_event(types.SimpleNamespace(value="prompt")), {"state": "running"})
        self.assertEqual(commands, [])
        self.assertEqual(prompts, ["new task"])
        self.assertEqual(bridge.stats()["task"], "new task")

        bridge._prompt_handler = lambda prompt: False
        client.prompt = "fallback"
        self.assertEqual(bridge._on_event(types.SimpleNamespace(value="prompt")), {"state": "idle"})
        self.assertEqual(commands, ["stop"])
        bridge.close()

    def test_service_live_prompt_updates_policy_without_stop(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = tmp.name
        cfg = make_cfg()
        cfg.driver.mode = "fake"
        cfg.arms["follower_l"] = ArmConfig(home=list(READY))

        class PromptPolicy:
            prompt = "old"
            action_hz = 20.0
            action_space = "joint"
            embodiment_config = CONFIG
            required_state_parts = ["arm_q", "arm_dq"]
            stats = None

            def __init__(self):
                self.prompts = []

            def set_task(self, prompt):
                self.prompt = prompt
                self.prompts.append(prompt)

            def __call__(self, obs):
                return np.zeros((2, 7))

            def close(self):
                pass

        policy = PromptPolicy()
        svc = StationService(
            cfg,
            Credentials(),
            cfg_path=Path(tmp.name) / "station.yaml",
            creds_path=Path(tmp.name) / "credentials",
            driver=FakeArmDriver(max_joint_speed=0.5, q0=np.asarray(READY)),
            policy_factory=lambda: policy,
            local=True,
            live_enabled=False,
            log_dir=Path(tmp.name) / "logs",
        )
        svc.start()
        try:
            res = svc.command("start")
            self.assertTrue(res["ok"], res)
            self.assertTrue(svc._live_prompt("pick the red block"))
            self.assertEqual(policy.prompt, "pick the red block")
            self.assertIn("pick the red block", svc.snapshot()["policy"]["prompt"])
            self.assertEqual(svc.snapshot()["station"]["state"], "running")
            cfg.policy.prompt_hot_reload = False
            self.assertFalse(svc._live_prompt("ignored"))
        finally:
            svc.shutdown()
            if old is None:
                os.environ.pop("LITEARM_HOME", None)
            else:
                os.environ["LITEARM_HOME"] = old
            tmp.cleanup()


class TrainedInputsTest(unittest.TestCase):
    def test_aspect_and_prompt_warnings(self) -> None:
        trained = {
            "cameras": {"top": [[640, 480]]},
            "prompts": ["pick up the ball"],
        }
        self.assertEqual(
            trained_input_warnings(
                trained, "model", camera_sizes={"top": (640, 480)}, prompt="pick up the ball"
            ),
            [],
        )
        warnings = trained_input_warnings(
            trained,
            "model",
            camera_sizes={"top": (640, 200)},
            prompt="make a sandwich",
        )
        self.assertTrue(any("camera 'top'" in w for w in warnings))
        self.assertTrue(any("prompt" in w for w in warnings))
        self.assertEqual(trained_input_warnings(None, "model"), [])


class CliTcpCalibrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg_path = self.tmp / "station.yaml"
        save_station_config(make_cfg(), self.cfg_path)

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def test_tcp_show_set_reset(self) -> None:
        import contextlib
        import io

        from litearm_station.cli import main as cli_main

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli_main([
                "--config", str(self.cfg_path),
                "calibrate", "tcp",
                "--xyz", "0.01", "0.02", "0.03",
                "--rpy", "0", "0", "0",
                "--yes",
            ])
        self.assertEqual(code, 0)
        saved = load_station_config(self.cfg_path)
        self.assertEqual(saved.policy.eef["tcp"]["xyz"], [0.01, 0.02, 0.03])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli_main(["--config", str(self.cfg_path), "calibrate", "tcp", "--show"])
        self.assertEqual(code, 0)
        self.assertIn("0.01", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli_main(["--config", str(self.cfg_path), "calibrate", "tcp", "--reset"])
        self.assertEqual(code, 0)
        saved = load_station_config(self.cfg_path)
        self.assertEqual(saved.policy.eef["tcp"]["xyz"], [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
