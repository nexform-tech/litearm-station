"""MuJoCo scene camera registered as the ``mujoco`` camera type.

Reads the running driver's public ``scene_snapshot()`` and renders offscreen. The ``mujoco``
library is imported lazily in :meth:`MuJoCoCamera.open`.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from litearm_station.cameras import CameraError, CameraSource


class MuJoCoCamera(CameraSource):
    """Offscreen MuJoCo camera rendering from a driver's immutable scene snapshot."""

    def __init__(self, *, name: str, driver: Any, camera_cfg: Any) -> None:
        self.name = name
        self.driver = driver
        self.width = int(getattr(camera_cfg, "width", 640) or 640)
        self.height = int(getattr(camera_cfg, "height", 480) or 480)
        self.scene_camera = getattr(camera_cfg, "scene_camera", "") or ""
        self.lookat = getattr(camera_cfg, "lookat", None)
        self.distance = getattr(camera_cfg, "distance", None)
        self.azimuth = getattr(camera_cfg, "azimuth", None)
        self.elevation = getattr(camera_cfg, "elevation", None)
        self._lock = threading.Lock()
        self._renderer = None
        self._data = None
        self._camera = None
        self._option = None

    def _snapshot(self):
        getter = getattr(self.driver, "scene_snapshot", None)
        if callable(getter):
            return getter()
        return None

    def open(self) -> None:
        if self._renderer is not None:
            return
        snapshot = self._snapshot()
        if snapshot is None:
            raise CameraError(
                f"camera {self.name}: driver has no MuJoCo scene snapshot "
                "(use the litearm-driver-litearm-mujoco driver)"
            )
        model = snapshot[0]
        try:
            import mujoco
        except ImportError as exc:
            raise CameraError(
                "MuJoCo is required for type 'mujoco' cameras; install litearm-driver-litearm-mujoco"
            ) from exc
        try:
            renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        except Exception as exc:  # noqa: BLE001 - GL backend failures surface here
            raise CameraError(f"camera {self.name}: offscreen MuJoCo rendering failed: {exc}") from exc
        camera = mujoco.MjvCamera()
        if self.scene_camera:
            camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.scene_camera)
            if camera_id < 0:
                renderer.close()
                raise CameraError(f"camera {self.name}: scene camera {self.scene_camera!r} not found")
            camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = camera_id
        else:
            if self.lookat is None or self.distance is None or self.azimuth is None or self.elevation is None:
                renderer.close()
                raise CameraError(
                    f"camera {self.name}: mujoco free camera needs lookat, distance, azimuth and elevation"
                )
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = np.asarray(self.lookat, dtype=float)
            camera.distance = float(self.distance)
            camera.azimuth = float(self.azimuth)
            camera.elevation = float(self.elevation)
        self._renderer = renderer
        self._data = mujoco.MjData(model)
        self._camera = camera
        self._option = mujoco.MjvOption()

    def read_rgb(self) -> np.ndarray | None:
        with self._lock:
            if self._renderer is None or self._data is None:
                return None
            snapshot = self._snapshot()
            if snapshot is None:
                return None
            import mujoco

            model, qpos, qvel, sim_time = snapshot
            data = self._data
            if data.qpos.shape != qpos.shape or data.qvel.shape != qvel.shape:
                return None
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            data.time = sim_time
            mujoco.mj_forward(model, data)
            self._renderer.update_scene(data, camera=self._camera, scene_option=self._option)
            image = self._renderer.render()
            return np.array(image, dtype=np.uint8, copy=True)

    def read_jpeg(self) -> bytes | None:
        rgb = self.read_rgb()
        if rgb is None:
            return None
        try:
            import cv2  # type: ignore
        except ImportError:
            return None
        ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buffer.tobytes() if ok else None

    def close(self) -> None:
        with self._lock:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:  # noqa: BLE001
                    pass
                self._renderer = None
            self._data = None
            self._camera = None
            self._option = None


def create_mujoco_camera(name: str, camera_cfg: Any, driver: Any = None) -> CameraSource:
    """Factory for the statically registered ``mujoco`` camera type."""
    if driver is None or not callable(getattr(driver, "scene_snapshot", None)):
        raise CameraError(
            f"camera {name}: type 'mujoco' needs a MuJoCo driver (install/enable litearm-driver-litearm-mujoco)"
        )
    return MuJoCoCamera(name=name, driver=driver, camera_cfg=camera_cfg)


__all__ = ["MuJoCoCamera", "create_mujoco_camera"]
