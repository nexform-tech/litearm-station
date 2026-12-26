"""Camera sources: V4L2 via OpenCV when available, plus a fake source for tests."""

from .base import CameraError, CameraSource, create_camera

__all__ = ["CameraError", "CameraSource", "create_camera"]
