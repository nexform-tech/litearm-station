from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from litearm_station.cli import main as cli_main
from litearm_station.config import (
    ArmConfig,
    ConfigError,
    Credentials,
    StationConfig,
    calibration_digest,
    load_calibration,
    load_station_config,
    resolve_postprocess,
    save_calibration,
    save_station_config,
    validate_station_config,
)
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService, control_config

READY = [0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.0]
WINDOW = {"ready": list(READY), "span": [0.2] * 7}


def make_cfg() -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.robot.serial = "LA4-A-001"
    cfg.robot.embodiment = "litearm"
    cfg.driver.mode = "fake"
    cfg.arms["follower_l"] = ArmConfig(home=list(READY))
    cfg.station.control_hz = 50.0
    cfg.station.max_speed = 0.5
    cfg.policy.action_hz = 20.0
    return cfg


class PostprocessMergeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.cfg = make_cfg()

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def test_merge_priority_device_over_station_over_model(self) -> None:
        self.cfg.policy.postprocess = {
            "window": WINDOW,
            "ema_alpha": 0.4,
            "level_offset": [0.01] * 7,
        }
        model_defaults = {
            "window": {"ready": [0.0] * 7, "span": [0.1] * 7},
            "ema_alpha": 0.1,
            "max_speed": 0.8,
        }
        resolved = resolve_postprocess(
            self.cfg,
            actuators=[f"joint{i + 1}" for i in range(7)],
            checkpoint="model/a",
            model_defaults=model_defaults,
            device_id="dev_1",
        )
        self.assertEqual(resolved["sources"]["window"], "station.yaml")
        self.assertEqual(resolved["sources"]["ema_alpha"], "station.yaml")
        self.assertEqual(resolved["sources"]["max_speed"], "model_default")
        self.assertEqual(resolved["sources"]["level_offset"], "station.yaml")
        self.assertEqual(resolved["effective"]["max_speed"], 0.8)
        self.assertEqual(resolved["effective"]["ema_alpha"], 0.4)
        self.assertEqual(resolved["effective"]["level_offset"], [0.01] * 7)

        names = [f"joint{i + 1}" for i in range(7)]
        cal = {
            "checkpoint": "model/a",
            "actuators": names,
            "level_offset": [0.02] * 7,
            "ready_span_digest": calibration_digest(names, WINDOW["ready"], WINDOW["span"]),
            "calibrated_at": "2026-12-31T00:00:00Z",
            "stddev": [0.001] * 7,
        }
        save_calibration("dev_1", cal)
        resolved = resolve_postprocess(
            self.cfg,
            actuators=names,
            checkpoint="model/a",
            model_defaults=model_defaults,
            device_id="dev_1",
        )
        self.assertTrue(resolved["calibration_valid"])
        self.assertEqual(resolved["sources"]["level_offset"], "device_calibration")
        self.assertEqual(resolved["effective"]["level_offset"], [0.02] * 7)
        self.assertEqual(resolved["calibrated_at"], "2026-12-31T00:00:00Z")

        # Checkpoint change invalidates the device calibration.
        resolved = resolve_postprocess(
            self.cfg,
            actuators=names,
            checkpoint="model/b",
            model_defaults=model_defaults,
            device_id="dev_1",
        )
        self.assertFalse(resolved["calibration_valid"])
        self.assertEqual(resolved["sources"]["level_offset"], "station.yaml")
        self.assertTrue(any("recalibrate" in w for w in resolved["warnings"]))

        # Actuator list change invalidates the device calibration.
        resolved = resolve_postprocess(
            self.cfg,
            actuators=names + ["gripper"],
            checkpoint="model/a",
            model_defaults=model_defaults,
            device_id="dev_1",
        )
        self.assertFalse(resolved["calibration_valid"])

    def test_window_mismatch_and_limits_warning(self) -> None:
        self.cfg.policy.postprocess = {"window": WINDOW, "level_offset": [0.0] * 7}
        resolved = resolve_postprocess(
            self.cfg,
            actuators=[f"joint{i + 1}" for i in range(8)],
            limits=[[-3.0, 3.0]] * 8,
            checkpoint="m",
            device_id="dev_1",
        )
        self.assertTrue(any("window width" in e for e in resolved["errors"]))
        self.assertTrue(any("level_offset length" in e for e in resolved["errors"]))
        resolved = resolve_postprocess(
            self.cfg,
            actuators=[f"joint{i + 1}" for i in range(7)],
            limits=[[0.0, 0.2]] * 7,
            checkpoint="m",
            device_id="dev_1",
        )
        self.assertTrue(any("exceeds controller limits" in w for w in resolved["warnings"]))

    def test_invalid_config_rejected(self) -> None:
        bad = make_cfg()
        bad.policy.postprocess = {"window": WINDOW, "unknown": 1}
        with self.assertRaises(ConfigError):
            validate_station_config(bad)


class TargetBiasDriver(FakeArmDriver):
    pass


class CalibrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg = make_cfg()
        self.cfg.policy.postprocess = {"window": WINDOW, "ema_alpha": 1.0}
        self.cfg_path = self.tmp / "station.yaml"
        save_station_config(self.cfg, self.cfg_path)

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def _service(self, driver, *, dry_run=False, policy_factory=None):
        return StationService(
            self.cfg,
            Credentials(),
            cfg_path=self.cfg_path,
            creds_path=self.tmp / "credentials",
            driver=driver,
            policy_factory=policy_factory or (lambda: (lambda obs: np.zeros(7))),
            dry_run=dry_run,
            local=True,
            live_enabled=False,
            log_dir=self.tmp / "logs",
        )

    def test_calibration_recovers_bias_and_applies_offset(self) -> None:
        bias = np.array([0.04, -0.03, 0.02, 0.0, -0.01, 0.03, -0.02])
        driver = FakeArmDriver(
            max_joint_speed=0.5, q0=np.asarray(READY), target_bias=bias
        )
        svc = self._service(driver)
        svc.start()
        try:
            preview = svc.calibrate_postprocess(0.25, apply=False)
            self.assertTrue(preview["ok"], preview)
            np.testing.assert_allclose(preview["level_offset"], bias, atol=2e-3)
            self.assertFalse(preview["applied"])
            self.assertIsNone(load_calibration("dev_1"))

            res = svc.calibrate_postprocess(0.25, apply=True)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["applied"])
            cal = load_calibration("dev_1")
            self.assertIsNotNone(cal)
            self.assertEqual(cal["checkpoint"], self.cfg.policy.checkpoint)
            self.assertEqual(cal["actuators"], [f"joint{i + 1}" for i in range(7)])
            np.testing.assert_allclose(cal["level_offset"], bias, atol=2e-3)
            self.assertTrue(svc.postprocess_info()["calibration"]["valid"])

            started = svc.command("start")
            self.assertTrue(started["ok"], started)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                q = np.asarray(svc.snapshot()["station"]["q"])
                if np.allclose(q, READY, atol=5e-3):
                    break
                time.sleep(0.02)
            snap = svc.snapshot()
            self.assertEqual(snap["station"]["state"], "running")
            np.testing.assert_allclose(np.asarray(snap["station"]["q"]), READY, atol=1e-2)
            self.assertIn("policy_postprocess", snap["station"])
        finally:
            svc.shutdown()

    def test_noise_and_large_offset_rejected(self) -> None:
        class NoisyDriver(FakeArmDriver):
            def read_actuation(self):
                t, q, dq = super().read_actuation()
                noise = 0.05 if (len(self.commands) % 2 == 0) else -0.05
                return t, q + noise, dq

        svc = self._service(NoisyDriver(max_joint_speed=0.5, q0=np.asarray(READY)))
        svc.start()
        try:
            res = svc.calibrate_postprocess(0.2, apply=True)
            self.assertFalse(res["ok"])
            self.assertIn("stddev", res["error"])
            self.assertIsNone(load_calibration("dev_1"))
        finally:
            svc.shutdown()

        huge = FakeArmDriver(
            max_joint_speed=0.5, q0=np.asarray(READY), target_bias=[0.5] * 7
        )
        svc = self._service(huge)
        svc.start()
        try:
            res = svc.calibrate_postprocess(0.2, apply=True)
            self.assertFalse(res["ok"])
            self.assertIn("exceeds guard", res["error"])
            self.assertIsNone(load_calibration("dev_1"))
        finally:
            svc.shutdown()

    def test_calibration_rejected_when_running_error_or_dry_run(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.5, q0=np.asarray(READY))
        svc = self._service(driver)
        svc.start()
        try:
            svc._open_driver_and_controller()
            from litearm_station.station.controller import StationState

            svc._controller.state = StationState.RUNNING
            res = svc.calibrate_postprocess(0.1)
            self.assertFalse(res["ok"])
            self.assertIn("running", res["error"])
            svc._controller.state = StationState.ERROR
            res = svc.calibrate_postprocess(0.1)
            self.assertFalse(res["ok"])
            self.assertIn("error", res["error"])
        finally:
            svc.shutdown()

        dry = self._service(FakeArmDriver(read_only=True), dry_run=True)
        dry.start()
        try:
            res = dry.calibrate_postprocess(0.1)
            self.assertFalse(res["ok"])
            self.assertIn("dry-run", res["error"])
        finally:
            dry.shutdown()

    def test_estop_during_calibration_aborts_without_writing(self) -> None:
        holder: dict = {}

        class EstopDriver(FakeArmDriver):
            def __init__(self) -> None:
                super().__init__(max_joint_speed=0.5, q0=np.asarray(READY))
                self.ticks = 0

            def tick(self) -> None:
                super().tick()
                self.ticks += 1
                if self.ticks == 3 and holder.get("svc") is not None:
                    holder["svc"].command("estop")

        driver = EstopDriver()
        svc = self._service(driver)
        holder["svc"] = svc
        svc.start()
        try:
            res = svc.calibrate_postprocess(0.4, apply=True)
            self.assertFalse(res["ok"])
            self.assertTrue(res["aborted"])
            self.assertIn("estop", res["error"])
            self.assertIsNone(load_calibration("dev_1"))
            self.assertEqual(svc.snapshot()["station"]["state"], "safe_stop")
        finally:
            svc.shutdown()

    def test_update_postprocess_validates_and_rejects_running(self) -> None:
        driver = FakeArmDriver(max_joint_speed=0.5, q0=np.asarray(READY))
        svc = self._service(driver)
        svc.start()
        try:
            info = svc.update_postprocess({"window": WINDOW, "ema_alpha": 0.5})
            self.assertEqual(info["effective"]["ema_alpha"], 0.5)
            saved = load_station_config(self.cfg_path)
            self.assertEqual(saved.policy.postprocess["window"]["ready"], READY)
            with self.assertRaises(ConfigError):
                svc.update_postprocess({"window": WINDOW, "max_speed": 99})
            with self.assertRaises(ConfigError):
                svc.update_postprocess({"window": {"ready": [0.0] * 7, "span": [0.1] * 7},
                                        "level_offset": [0.0] * 3})
            svc.command("start")
            with self.assertRaises(Exception):
                svc.update_postprocess({"ema_alpha": 0.2})
        finally:
            svc.shutdown()


class PostprocessCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg_path = self.tmp / "station.yaml"
        self.creds_path = self.tmp / "credentials"
        self.cfg = make_cfg()
        save_station_config(self.cfg, self.cfg_path)
        self.creds_path.write_text("LITEARM_API_KEY=lta_test_key\n", encoding="utf-8")

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def _run(self, argv):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(["--config", str(self.cfg_path), "--credentials", str(self.creds_path), "policy", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_show_set_reset_and_import(self) -> None:
        code, out, err = self._run(["postprocess", "show", "--json"])
        self.assertEqual(code, 0, err)
        body = json.loads(out)
        self.assertEqual(body["effective"], {})

        code, out, err = self._run([
            "postprocess", "set",
            "--ready", *[str(v) for v in READY],
            "--span", *["0.2"] * 7,
            "--ema-alpha", "0.3",
        ])
        self.assertEqual(code, 0, err)
        saved = load_station_config(self.cfg_path)
        self.assertEqual(saved.policy.postprocess["ema_alpha"], 0.3)
        self.assertEqual(len(saved.policy.postprocess["window"]["ready"]), 7)

        model_defaults = {"window": WINDOW, "ema_alpha": 0.25, "max_speed": 0.6}
        with patch(
            "litearm_station.gui.service.fetch_contract_extras",
            return_value={"postprocess": model_defaults},
        ):
            code, out, err = self._run(["postprocess", "import", "--checkpoint", "m1", "--write"])
        self.assertEqual(code, 0, err)
        self.assertIn("model_defaults", out)
        saved = load_station_config(self.cfg_path)
        self.assertEqual(saved.policy.postprocess["ema_alpha"], 0.25)
        self.assertEqual(saved.policy.postprocess["max_speed"], 0.6)

        # Device calibration is cleared by reset; --all also clears station.yaml.
        save_calibration("dev_1", {"checkpoint": "", "actuators": [], "level_offset": [0.0] * 7})
        code, out, err = self._run(["postprocess", "reset", "--all"])
        self.assertEqual(code, 0, err)
        saved = load_station_config(self.cfg_path)
        self.assertIsNone(saved.policy.postprocess)
        self.assertIsNone(load_calibration("dev_1"))

    def test_set_rejects_mismatched_width(self) -> None:
        code, out, err = self._run(["postprocess", "set", "--ready", "0", "0", "--span", "1", "1"])
        self.assertEqual(code, 1)
        self.assertIn("error", err)

    def test_calibrate_requires_yes_and_runs_preview(self) -> None:
        code, out, err = self._run(["postprocess", "calibrate", "--duration", "0.1"])
        self.assertEqual(code, 1)
        self.assertIn("--yes", err)

        cfg = load_station_config(self.cfg_path)
        cfg.policy.postprocess = {"window": WINDOW, "ema_alpha": 1.0}
        save_station_config(cfg, self.cfg_path)
        code, out, err = self._run(["postprocess", "calibrate", "--duration", "0.1", "--yes"])
        self.assertEqual(code, 0, err)
        body = json.loads(out)
        self.assertTrue(body["ok"], body)
        self.assertFalse(body["applied"])


class PostprocessApiTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            from fastapi.testclient import TestClient
        except Exception:  # pragma: no cover
            self.skipTest("fastapi/httpx not installed")
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name
        self.tmp = Path(self._tmp.name)
        self.cfg = make_cfg()
        self.cfg.policy.postprocess = {"window": WINDOW, "ema_alpha": 1.0}
        self.cfg_path = self.tmp / "station.yaml"
        save_station_config(self.cfg, self.cfg_path)
        self.driver = FakeArmDriver(
            max_joint_speed=0.5,
            q0=np.asarray(READY),
            target_bias=[0.01, 0, 0, 0, 0, 0, 0],
        )
        self.svc = StationService(
            self.cfg,
            Credentials(),
            cfg_path=self.cfg_path,
            creds_path=self.tmp / "credentials",
            driver=self.driver,
            policy_factory=lambda: (lambda obs: np.zeros(7)),
            local=True,
            live_enabled=False,
            log_dir=self.tmp / "logs",
        )
        self.svc.start()
        from litearm_station.gui.server import create_app

        self.app = create_app(self.svc, ui_dir=self.tmp / "no-ui")
        self.http = TestClient(self.app, base_url="http://127.0.0.1:8765")

    def tearDown(self) -> None:
        self.http.close()
        self.svc.shutdown()
        if self._old is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old
        self._tmp.cleanup()

    def test_get_post_calibrate_and_delete(self) -> None:
        res = self.http.get("/api/policy/postprocess")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["effective"]["ema_alpha"], 1.0)
        self.assertEqual(len(body["actuators"]), 7)

        res = self.http.post("/api/policy/postprocess", json={"ema_alpha": 0.4})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertEqual(res.json()["effective"]["ema_alpha"], 0.4)

        res = self.http.post("/api/policy/postprocess", json={"ema_alpha": 9})
        self.assertEqual(res.status_code, 400)

        res = self.http.post(
            "/api/policy/postprocess/calibrate",
            json={"duration_s": 0.15, "dry_preview": True},
        )
        self.assertEqual(res.status_code, 200, res.text)
        cal = res.json()
        self.assertTrue(cal["ok"], cal)
        self.assertFalse(cal["applied"])
        self.assertAlmostEqual(cal["level_offset"][0], 0.01, places=3)

        res = self.http.post(
            "/api/policy/postprocess/calibrate", json={"duration_s": 0.15, "apply": True}
        )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["applied"])
        self.assertTrue((self.tmp / "calibrations" / "dev_1.yaml").exists())
        self.assertTrue(self.svc.snapshot()["station"]["policy_postprocess"]["calibration_valid"])

        res = self.http.delete("/api/policy/postprocess/calibration")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["deleted"])
        self.assertFalse((self.tmp / "calibrations" / "dev_1.yaml").exists())


if __name__ == "__main__":
    unittest.main()
