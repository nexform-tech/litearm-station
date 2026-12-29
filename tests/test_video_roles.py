from __future__ import annotations

import base64
import unittest

from litearm_station.cameras import CameraManager
from litearm_station.cameras.base import FakeCamera
from litearm_station.config import CameraConfig, StationConfig


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class CountingCamera(FakeCamera):
    def __init__(self, name="cam", fail_after: int | None = None):
        super().__init__(name)
        self.reads = 0
        self.fail_after = fail_after

    def read_jpeg(self):
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            return None
        return super().read_jpeg()


def make_cfg() -> StationConfig:
    cfg = StationConfig()
    cfg.cameras["top_cam"] = CameraConfig(type="fake", role="top")
    cfg.cameras["wrist_cam"] = CameraConfig(type="fake", role="wrist")
    cfg.cameras["direct"] = CameraConfig(type="fake", role="other")
    cfg.policy.camera_hz = 10.0
    cfg.policy.video_max_age_s = 0.3
    return cfg


class VideoRolesTest(unittest.TestCase):
    def test_role_mapping_explicit_role_and_name(self) -> None:
        cfg = make_cfg()
        cfg.policy.video_roles = {"wrist": "top_cam"}
        manager = CameraManager(cfg, background=False)
        self.assertEqual(manager.camera_for_role("wrist"), "top_cam")
        self.assertEqual(manager.camera_for_role("top"), "top_cam")
        self.assertEqual(manager.camera_for_role("direct"), "direct")
        self.assertIsNone(manager.camera_for_role("missing"))
        self.assertIn("wrist", manager.video_roles)
        src = manager.camera_sources()
        self.assertIn("top_cam", src)

    def test_frames_for_roles_returns_base64_no_prefix(self) -> None:
        cfg = make_cfg()
        clock = FakeClock()
        manager = CameraManager(cfg, background=False, clock=clock)
        frames, missing = manager.frames_for_roles(["top", "wrist"], now=0.0)
        self.assertEqual(missing, [])
        self.assertEqual(set(frames), {"video.top", "video.wrist"})
        for value in frames.values():
            self.assertFalse(value.startswith("data:"))
            self.assertTrue(base64.b64decode(value).startswith(b"\xff\xd8"))

    def test_camera_hz_throttles_reads(self) -> None:
        cfg = make_cfg()
        clock = FakeClock()
        cams = {}
        factory_calls = []

        def factory(name, cam_cfg, driver=None):
            cams[name] = CountingCamera(name)
            factory_calls.append(name)
            return cams[name]

        manager = CameraManager(cfg, camera_factory=factory, background=False, clock=clock)
        manager.get_frame_b64("top", now=0.0)
        self.assertEqual(cams["top_cam"].reads, 1)
        # within 1/camera_hz (0.1s): cached frame reused, no new read
        manager.get_frame_b64("top", now=0.05)
        self.assertEqual(cams["top_cam"].reads, 1)
        # after interval: a fresh read happens
        manager.get_frame_b64("top", now=0.11)
        self.assertEqual(cams["top_cam"].reads, 2)
        manager.close()

    def test_stale_frame_degrades_to_missing(self) -> None:
        cfg = make_cfg()
        clock = FakeClock()
        cam = CountingCamera("top")
        manager = CameraManager(
            cfg, camera_factory=lambda name, cam_cfg, driver=None: cam,
            background=False, clock=clock,
        )
        frames, missing = manager.frames_for_roles(["top"], now=0.0)
        self.assertEqual(missing, [])
        cam.fail_after = 1
        # advance past max_age -> capture fails, cached frame is stale -> missing
        frames, missing = manager.frames_for_roles(["top"], now=0.5)
        self.assertEqual(missing, ["top"])
        status = manager.frame_status("top", now=0.5)
        self.assertFalse(status["fresh"])
        self.assertIn(status["reason"], ("stale", "no_frame", "error"))
        manager.close()

    def test_unknown_role_missing_no_camera(self) -> None:
        cfg = make_cfg()
        manager = CameraManager(cfg, background=False)
        jpeg, reason = manager.get_frame("nope", now=0.0)
        self.assertIsNone(jpeg)
        self.assertEqual(reason, "no_camera")
        frames, missing = manager.frames_for_roles(["nope", "top"], now=0.0)
        self.assertEqual(missing, ["nope"])
        self.assertIn("video.top", frames)
        manager.close()

    def test_camera_failure_does_not_crash_other_role(self) -> None:
        cfg = make_cfg()

        def factory(name, cam_cfg, driver=None):
            if name == "wrist_cam":
                raise RuntimeError("no device")
            return CountingCamera(name)

        manager = CameraManager(cfg, camera_factory=factory, background=False)
        frames, missing = manager.frames_for_roles(["wrist", "top"], now=0.0)
        self.assertEqual(missing, ["wrist"])
        self.assertIn("video.top", frames)
        manager.close()

    def test_reference_counted_stream(self) -> None:
        cfg = make_cfg()
        manager = CameraManager(cfg, background=False)
        with manager.camera_stream("top_cam") as cam:
            self.assertTrue(cam.opened)
            self.assertIn("top_cam", manager._cameras)
            with manager.camera_stream("top_cam"):
                pass
            self.assertIn("top_cam", manager._cameras)
        self.assertNotIn("top_cam", manager._cameras)


if __name__ == "__main__":
    unittest.main()
