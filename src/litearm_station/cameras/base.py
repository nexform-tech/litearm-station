from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from ..discovery import discover_cameras


class CameraError(Exception):
    """Camera could not be opened or read."""


class CameraSource(ABC):
    name: str = "camera"

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read_jpeg(self) -> bytes | None: ...

    @abstractmethod
    def close(self) -> None: ...


class FakeCamera(CameraSource):
    """Synthetic camera for tests and demos; never touches hardware.

    ``read_jpeg`` keeps returning a tiny placeholder JPEG; ``read_rgb`` draws a moving
    pattern so the Live View page shows a visibly live (non-frozen) picture.
    """

    # 1x1 JPEG (public domain minimal baseline image).
    _TINY_JPEG = bytes.fromhex(
        "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707"
        "070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c"
        "1c2837292c30313434341f27393d38323c2e333432ffc0000b080001000101011100"
        "ffc4001f0000010501010101010100000000000000000102030405060708090a0bff"
        "c400b5100002010303020403050504040000017d0102030004110512213141061351"
        "6107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728"
        "292a3435363738393a434445464748494a535455565758595a636465666768696a73"
        "7475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2"
        "b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8"
        "e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00fbd3ffd9"
    )

    def __init__(self, name: str = "fake") -> None:
        self.name = name
        self.opened = False

    def open(self) -> None:
        self.opened = True

    def read_jpeg(self) -> bytes | None:
        return self._TINY_JPEG if self.opened else None

    def read_rgb(self) -> np.ndarray | None:
        if not self.opened:
            return None
        height, width = 240, 320
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = np.linspace(20, 90, width, dtype=np.uint8)[None, :]
        frame[:, :, 1] = np.linspace(30, 110, height, dtype=np.uint8)[:, None]
        frame[:, :, 2] = 60
        phase = int((time.monotonic() * 60.0) % width)
        frame[40:200, phase : min(width, phase + 24), :] = (240, 220, 40)
        frame[100:140, 40:280, 1:3] = (200, 80)
        return frame

    def close(self) -> None:
        self.opened = False


class V4l2Camera(CameraSource):
    """V4L2 camera through OpenCV (optional dependency)."""

    def __init__(self, device: str, name: str = "v4l2", width: int = 640, height: int = 480) -> None:
        self.device = device
        self.name = name
        self.width = width
        self.height = height
        self._cap = None

    def open(self) -> None:
        if not Path(self.device).exists():
            raise CameraError(f"camera device not found: {self.device}")
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise CameraError("OpenCV (cv2) is required for V4L2 cameras") from exc
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise CameraError(f"failed to open camera {self.device}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def read_jpeg(self) -> bytes | None:
        if self._cap is None:
            return None
        import cv2  # type: ignore

        ok, frame = self._cap.read()
        if not ok:
            return None
        encoded, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if encoded else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def create_camera(name: str, camera_cfg, driver=None) -> CameraSource:
    kind = getattr(camera_cfg, "type", "") or ""
    device = getattr(camera_cfg, "device", "") or ""
    width = int(getattr(camera_cfg, "width", 640) or 640)
    height = int(getattr(camera_cfg, "height", 480) or 480)
    if kind == "fake":
        return FakeCamera(name=name)
    if kind == "mujoco":
        from .mujoco import MuJoCoCamera

        if driver is None:
            raise CameraError(f"camera {name}: type 'mujoco' needs the simulation driver")
        return MuJoCoCamera(name=name, driver=driver, camera_cfg=camera_cfg)
    if kind == "v4l2":
        if not device:
            raise CameraError(f"camera {name}: type 'v4l2' needs a device path")
        return V4l2Camera(device=device, name=name, width=width, height=height)
    if kind not in ("",):
        raise CameraError(f"camera {name}: unknown type {kind!r}")
    if not device:
        found = discover_cameras()
        device = found[0] if found else ""
    if not device:
        return FakeCamera(name=name)
    return V4l2Camera(device=device, name=name, width=width, height=height)
