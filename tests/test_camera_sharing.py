"""Camera sharing tests: one physical camera source feeds Live View, GUI preview and model frames."""

from __future__ import annotations

import base64
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from litearm_station.cameras import CameraManager
from litearm_station.cameras.base import CameraError, FakeCamera
from litearm_station.cameras.manager import MAX_CAPTURE_HZ, FrameSnapshot
from litearm_station.config import ArmConfig, CameraConfig, Credentials, StationConfig
from litearm_station.drivers.fake import FakeArmDriver
from litearm_station.gui.service import StationService
from litearm_station.station.live import LiveViewBridge


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class CountingCamera(FakeCamera):
    """FakeCamera recording opens/reads/closes and detecting post-close or concurrent reads."""

    def __init__(
        self,
        name: str = "cam",
        *,
        fail_open_times: int = 0,
        fail_read_times: int = 0,
        read_delay_s: float = 0.0,
    ) -> None:
        super().__init__(name)
        self.opens = 0
        self.closes = 0
        self.jpeg_reads = 0
        self.rgb_reads = 0
        self.read_after_close = 0
        self.active_reads = 0
        self.max_active_reads = 0
        self.fail_open_times = fail_open_times
        self.fail_read_times = fail_read_times
        self.read_delay_s = read_delay_s
        self._closed_flag = False
        self._lock = threading.Lock()

    def open(self) -> None:
        with self._lock:
            if self.fail_open_times > 0:
                self.fail_open_times -= 1
                raise CameraError("device busy")
            self.opens += 1
            self._closed_flag = False
        super().open()

    def _begin_read(self) -> bool:
        with self._lock:
            if self._closed_flag:
                self.read_after_close += 1
            if self.fail_read_times > 0:
                self.fail_read_times -= 1
                raise CameraError("read failed")
            self.active_reads += 1
            self.max_active_reads = max(self.max_active_reads, self.active_reads)
            return True

    def _end_read(self) -> None:
        with self._lock:
            self.active_reads -= 1

    def read_jpeg(self):
        self._begin_read()
        try:
            self.jpeg_reads += 1
            if self.read_delay_s:
                time.sleep(self.read_delay_s)
            return super().read_jpeg()
        finally:
            self._end_read()

    def read_rgb(self):
        self._begin_read()
        try:
            self.rgb_reads += 1
            if self.read_delay_s:
                time.sleep(self.read_delay_s)
            return super().read_rgb()
        finally:
            self._end_read()

    def close(self) -> None:
        with self._lock:
            self.closes += 1
            self._closed_flag = True
        super().close()


class JpegOnlyCamera:
    def __init__(self, name: str = "jpeg") -> None:
        self.name = name
        self.opened = False

    def open(self) -> None:
        self.opened = True

    def read_jpeg(self) -> bytes:
        return FakeCamera._TINY_JPEG if self.opened else None

    def close(self) -> None:
        self.opened = False


class FakeLiveClient:
    def __init__(self, *, streams: list[str] | None = None) -> None:
        self.streams = list(streams or [])
        self.callbacks: list[tuple] = []
        self.streams_calls: list[dict] = []
        self.closed = False
        self.linked = True

    def register_callback(self, callback, *, home=False, reset=False, prompt=False) -> None:
        self.callbacks.append((callback, home, reset, prompt))

    def stats(self) -> dict:
        return {"linked": self.linked, "streams": list(self.streams), "reconnects": 0, "errors": 0,
                "dropped_frames": {}}

    def stream(self, obs, status, **kwargs) -> None:
        self.streams_calls.append({"obs": dict(obs), "status": status, **kwargs})

    def get_prompt(self) -> str | None:
        return None

    def close(self) -> None:
        self.closed = True


class FakePlatformClient:
    def acquire_lease(self, device_id, session_id, *, ttl_seconds=None):
        return {"device_id": device_id, "session_id": session_id, "ttl_seconds": ttl_seconds}

    def heartbeat(self, device_id, *, status=None, firmware_version=None, sdk_version=None, capabilities=None):
        return {"id": device_id, "status": status}

    def release_lease(self, device_id, session_id):
        return {"device_id": device_id, "session_id": session_id, "released": True}


def make_cfg(names=("top",)) -> StationConfig:
    cfg = StationConfig()
    cfg.robot.id = "dev_1"
    cfg.driver.mode = "fake"
    for name in names:
        cfg.cameras[name] = CameraConfig(type="fake", role=name)
    cfg.policy.camera_hz = 10.0
    cfg.policy.video_max_age_s = 0.3
    return cfg


def wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class CameraManagerSharingTest(unittest.TestCase):
    def test_single_source_shared_by_subscribers_preview_and_model(self) -> None:
        cfg = make_cfg()
        created: list[CountingCamera] = []

        def factory(name, cam_cfg, driver=None):
            cam = CountingCamera(name)
            created.append(cam)
            return cam

        manager = CameraManager(cfg, camera_factory=factory, background=True)
        try:
            sub1 = manager.subscribe("top", fps=20)
            sub2 = manager.subscribe("top")
            self.assertTrue(wait_until(lambda: sub1.latest() is not None))
            snap1 = sub1.latest()
            snap2 = sub2.latest()
            self.assertIsInstance(snap1, FrameSnapshot)
            self.assertEqual(snap1.camera, "top")
            self.assertGreaterEqual(snap1.seq, 1)
            # Both subscribers read the same cached snapshot without touching the device.
            self.assertEqual(snap1.seq, snap2.seq)
            self.assertEqual(len(created), 1)
            reads_before = created[0].jpeg_reads + created[0].rgb_reads
            for _ in range(10):
                self.assertIsNotNone(sub1.latest())
                self.assertIsNotNone(sub2.latest_jpeg())
            self.assertEqual(created[0].jpeg_reads + created[0].rgb_reads, reads_before)
            self.assertIsInstance(snap1.rgb, np.ndarray)
            self.assertTrue(snap1.jpeg.startswith(b"\xff\xd8"))

            with manager.camera_stream("top"):
                self.assertIs(manager.acquire("top"), created[0])
                manager.release("top")
                b64, reason = manager.get_frame_b64("top")
                self.assertEqual(reason, "")
                self.assertTrue(base64.b64decode(b64).startswith(b"\xff\xd8"))
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].opens, 1)
            self.assertEqual(created[0].closes, 0)

            sub1.close()
            sub1.close()  # idempotent
            self.assertEqual(created[0].closes, 0)
            sub2.close()
            self.assertEqual(created[0].closes, 1)
        finally:
            manager.close()
        self.assertEqual(created[0].read_after_close, 0)

    def test_subscription_latest_is_cached_and_stale_frames_expire(self) -> None:
        cfg = make_cfg()
        clock = FakeClock()
        cam = CountingCamera("top")
        manager = CameraManager(
            cfg, camera_factory=lambda name, cam_cfg, driver=None: cam,
            background=False, clock=clock,
        )
        try:
            sub = manager.subscribe("top", fps=20)
            self.assertIsNone(sub.latest())
            snap = manager.capture_now("top")
            self.assertIsNotNone(snap)
            self.assertEqual(snap.seq, 1)
            self.assertEqual(sub.latest().seq, snap.seq)
            self.assertEqual(sub.latest_jpeg(), snap.jpeg)
            self.assertIs(sub.latest_live_payload(), snap.rgb)
            self.assertEqual(cam.jpeg_reads + cam.rgb_reads, 2)  # one jpeg + one rgb read
            clock.t = 0.5
            self.assertIsNone(sub.latest(max_age_s=0.3))
            self.assertIsNone(sub.latest_jpeg(max_age_s=0.3))
            self.assertIsNotNone(sub.latest(max_age_s=1.0))
            sub.close()
        finally:
            manager.close()

    def test_jpeg_only_camera_live_payload_is_base64_without_extra_encode(self) -> None:
        cfg = make_cfg()
        cam = JpegOnlyCamera("top")
        manager = CameraManager(
            cfg, camera_factory=lambda name, cam_cfg, driver=None: cam, background=False
        )
        try:
            with manager.subscription("top") as sub:
                snap = manager.capture_now("top")
                self.assertIsNotNone(snap)
                self.assertIsNone(snap.rgb)
                payload = sub.latest_live_payload()
                self.assertIsInstance(payload, str)
                self.assertEqual(base64.b64decode(payload), FakeCamera._TINY_JPEG)
        finally:
            manager.close()

    def test_reference_counting_across_subscription_and_preview(self) -> None:
        cfg = make_cfg()
        cam = CountingCamera("top")
        manager = CameraManager(
            cfg, camera_factory=lambda name, cam_cfg, driver=None: cam, background=False
        )
        try:
            sub = manager.subscribe("top")
            self.assertEqual(cam.opens, 1)
            with manager.camera_stream("top"):
                sub.close()
                self.assertEqual(cam.closes, 0)
                self.assertIn("top", manager._cameras)
            self.assertEqual(cam.closes, 1)
        finally:
            manager.close()

    def test_subscription_fps_raises_target_rate_and_is_capped(self) -> None:
        cfg = make_cfg()
        cfg.policy.camera_hz = 2.0
        cam = CountingCamera("top")
        manager = CameraManager(
            cfg, camera_factory=lambda name, cam_cfg, driver=None: cam, background=True
        )
        try:
            sub = manager.subscribe("top", fps=25)
            with manager._lock:
                self.assertEqual(manager._target_hz_locked("top"), 25.0)
            sub.set_fps(200)
            with manager._lock:
                self.assertEqual(manager._target_hz_locked("top"), MAX_CAPTURE_HZ)
            sub.set_fps(0.5)
            with manager._lock:
                self.assertEqual(manager._target_hz_locked("top"), 2.0)
            sub.set_fps(None)
            with manager._lock:
                self.assertEqual(manager._target_hz_locked("top"), 2.0)

            sub.set_fps(25)
            start_reads = cam.jpeg_reads + cam.rgb_reads
            time.sleep(0.45)
            reads = cam.jpeg_reads + cam.rgb_reads - start_reads
            # camera_hz alone would be ~1 read in 0.45s; the 25 fps subscriber drives more.
            self.assertGreaterEqual(reads, 4)
            sub.close()
        finally:
            manager.close()

    def test_open_failure_is_isolated_recorded_and_recovers(self) -> None:
        cfg = make_cfg(("recover", "bad", "ok"))
        cameras = {
            # First open fails; the first capture fails both readers, the next succeeds.
            "recover": CountingCamera("recover", fail_open_times=1, fail_read_times=2),
            "ok": CountingCamera("ok"),
        }

        def factory(name, cam_cfg, driver=None):
            if name == "bad":
                raise RuntimeError("no device")
            return cameras[name]

        manager = CameraManager(cfg, camera_factory=factory, background=True)
        try:
            sub_recover = manager.subscribe("recover", fps=20)  # must not raise
            sub_bad = manager.subscribe("bad", fps=20)
            sub_ok = manager.subscribe("ok", fps=20)
            self.assertTrue(wait_until(lambda: manager.camera_error("bad") == "no device"))
            # The failing camera keeps retrying and recovers once open/read succeed.
            self.assertTrue(wait_until(lambda: sub_recover.latest() is not None, timeout=2.0))
            self.assertEqual(manager.camera_error("recover"), "")
            self.assertTrue(wait_until(lambda: sub_ok.latest() is not None))
            self.assertEqual(manager.camera_error("ok"), "")
            self.assertIsNone(sub_bad.latest())
            self.assertEqual(cameras["recover"].opens, 1)
            self.assertEqual(cameras["recover"].read_after_close, 0)
            sub_recover.close()
            sub_bad.close()
            sub_ok.close()
        finally:
            manager.close()
        self.assertEqual(cameras["recover"].closes, 1)
        self.assertEqual(cameras["ok"].closes, 1)
        self.assertEqual(cameras["recover"].read_after_close, 0)

    def test_capture_now_is_single_flight_and_waiters_read_published_frame(self) -> None:
        cfg = make_cfg()
        cam = CountingCamera("top", read_delay_s=0.005)
        manager = CameraManager(
            cfg, camera_factory=lambda name, cam_cfg, driver=None: cam, background=True
        )
        errors: list[BaseException] = []

        def hammer() -> None:
            try:
                for _ in range(15):
                    snap = manager.capture_now("top", timeout_s=0.5)
                    if snap is not None:
                        assert snap.camera == "top"
                        assert snap.seq >= 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        try:
            with manager.subscription("top", fps=20):
                threads = [threading.Thread(target=hammer) for _ in range(4)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=5.0)
                self.assertEqual(errors, [])
                snap = manager.latest_snapshot("top")
                self.assertIsNotNone(snap)
                self.assertEqual(cam.max_active_reads, 1)
            self.assertEqual(cam.read_after_close, 0)
        finally:
            manager.close()
        self.assertEqual(cam.read_after_close, 0)

    def test_close_stops_capture_thread_and_camera(self) -> None:
        cfg = make_cfg()
        cam = CountingCamera("top")
        manager = CameraManager(
            cfg, camera_factory=lambda name, cam_cfg, driver=None: cam, background=True
        )
        sub = manager.subscribe("top", fps=20)
        self.assertTrue(wait_until(lambda: sub.latest() is not None))
        manager.close()
        self.assertTrue(wait_until(lambda: not manager._threads, timeout=1.0))
        self.assertFalse(any(t.name == "camera-top" and t.is_alive() for t in threading.enumerate()))
        self.assertEqual(cam.closes, 1)
        self.assertEqual(cam.read_after_close, 0)
        # A closed subscription returns no frames.
        self.assertIsNone(sub.latest())
        sub.close()


class LiveAndServiceSharingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_home = os.environ.get("LITEARM_HOME")
        os.environ["LITEARM_HOME"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old_home is None:
            os.environ.pop("LITEARM_HOME", None)
        else:
            os.environ["LITEARM_HOME"] = self._old_home
        self._tmp.cleanup()

    def _creds(self) -> Credentials:
        return Credentials(api_key="lta_key", api_url="http://localhost:3000",
                           gateway_url="http://127.0.0.1:8080")

    def test_live_bridge_subscribes_to_shared_manager_without_own_camera(self) -> None:
        cfg = make_cfg()
        cfg.live.enabled = True
        cfg.live.fps = 20
        cam = CountingCamera("top")
        calls: list[str] = []

        def factory(name, cam_cfg, driver=None):
            calls.append(name)
            return cam

        manager = CameraManager(cfg, camera_factory=factory, background=True)
        client = FakeLiveClient(streams=["top"])
        bridge = LiveViewBridge(
            cfg, self._creds(), camera_manager=manager,
            client_factory=lambda *a, **k: client,
        )
        self.assertIsNotNone(bridge._manager)
        self.assertEqual(bridge._camera_names, ["top"])
        bridge.start()
        try:
            self.assertTrue(wait_until(lambda: any("video.top" in c["obs"] for c in client.streams_calls)))
            self.assertEqual(calls, ["top"])
            self.assertEqual(cam.opens, 1)
            payload = next(c for c in client.streams_calls if "video.top" in c["obs"])["obs"]["video.top"]
            self.assertIsInstance(payload, np.ndarray)
            # GUI/model reads share the same source while Live is streaming.
            with manager.camera_stream("top"):
                b64, reason = manager.get_frame_b64("top")
                self.assertEqual(reason, "")
                self.assertTrue(base64.b64decode(b64).startswith(b"\xff\xd8"))
            self.assertEqual(calls, ["top"])
            self.assertEqual(cam.opens, 1)
            self.assertEqual(bridge.stats()["camera_errors"], {})
        finally:
            bridge.close()
            manager.close()
        self.assertEqual(cam.closes, 1)
        self.assertEqual(cam.read_after_close, 0)

    def test_station_service_live_preview_and_model_share_one_camera(self) -> None:
        cfg = make_cfg()
        cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.0] * 7)
        cfg.live.enabled = True
        cfg.live.fps = 20
        cfg.live.cameras = ["top"]
        cam = CountingCamera("top")
        factory_calls: list[str] = []

        def factory(name, cam_cfg, driver=None):
            factory_calls.append(name)
            return cam

        client = FakeLiveClient(streams=["top"])
        with mock.patch("litearm_station.cameras.manager.create_camera", factory), \
                mock.patch.object(LiveViewBridge, "_make_client", lambda self: client):
            service = StationService(
                cfg,
                self._creds(),
                client=FakePlatformClient(),
                driver=FakeArmDriver(max_joint_speed=0.5),
                policy_factory=lambda: (lambda obs: np.zeros(7)),
                live_enabled=True,
            )
            service.start()
            try:
                self.assertTrue(wait_until(lambda: any("video.top" in c["obs"] for c in client.streams_calls)))
                self.assertIsNotNone(service.live)
                self.assertIs(service.live._manager, service._camera_manager)
                self.assertEqual(factory_calls, ["top"])
                self.assertEqual(cam.opens, 1)
                self.assertTrue(wait_until(lambda: service.camera_frame_jpeg("top", max_age_s=1.0) is not None))
                jpeg = service.camera_frame_jpeg("top", max_age_s=1.0)
                self.assertTrue(jpeg.startswith(b"\xff\xd8"))
                # Model-style frame lookup and a second GUI preview both reuse the same source.
                with service.camera_stream("top"):
                    with service.camera_stream("top"):
                        b64, reason = service._camera_manager.get_frame_b64("top")
                        self.assertEqual(reason, "")
                        self.assertTrue(base64.b64decode(b64).startswith(b"\xff\xd8"))
                status = service._camera_status()["top"]
                self.assertEqual(status["error"], "")
                self.assertGreaterEqual(status["seq"], 1)
                self.assertIsNotNone(status["last_frame_at"])
                self.assertEqual(factory_calls, ["top"])
                self.assertEqual(cam.opens, 1)
                self.assertEqual(cam.closes, 0)
            finally:
                service.shutdown()
        self.assertEqual(cam.closes, 1)
        self.assertEqual(cam.read_after_close, 0)
        self.assertFalse(any(t.name.startswith("camera-") and t.is_alive() for t in threading.enumerate()))

    def test_service_without_live_uses_manager_for_preview(self) -> None:
        cfg = make_cfg()
        cfg.arms["follower_l"] = ArmConfig(port="/dev/ttyACM0", home=[0.0] * 7)
        cam = CountingCamera("top")
        factory_calls: list[str] = []
        with mock.patch(
            "litearm_station.cameras.manager.create_camera",
            lambda name, cam_cfg, driver=None: (factory_calls.append(name) or cam),
        ):
            service = StationService(
                cfg,
                self._creds(),
                client=FakePlatformClient(),
                driver=FakeArmDriver(max_joint_speed=0.5),
                policy_factory=lambda: (lambda obs: np.zeros(7)),
                live_enabled=False,
            )
            service.start()
            try:
                with service.camera_stream("top"):
                    self.assertTrue(
                        wait_until(lambda: service.camera_frame_jpeg("top", max_age_s=1.0) is not None)
                    )
                self.assertEqual(factory_calls, ["top"])
                self.assertEqual(cam.opens, 1)
                self.assertEqual(cam.closes, 1)
            finally:
                service.shutdown()
        self.assertEqual(cam.read_after_close, 0)


if __name__ == "__main__":
    unittest.main()
