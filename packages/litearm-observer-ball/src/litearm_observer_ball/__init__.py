"""Ball observation provider plugin.

Provides the ``ball_pos`` (3) and ``ball_vel`` (3) state parts used by
ping-pong style policies.  Two backends:

* ``mujoco`` / ``sim``: reads the simulated ball from the driver's generic
  ``scene_snapshot()`` and resets/drops it through ``scene_set_body_state()``
  on ``reset_episode()``;
* ``real``: wraps the existing LiteArm deployment tracker
  (``UdpBallSource`` / ``PaddleHistory`` / ``BounceTrack`` / ``BallEKF`` and the
  camera calibration check) unchanged from ``litearm_deploy_bounce.py``.

The plugin never modifies the tracking algorithms; it only exposes them through
the :class:`litearm_station.observations.ObservationProvider` contract.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from litearm_station.observations import BaseObservationProvider, ObservationContext, ObservationSample

BALL_WIDTHS = {"ball_pos": 3, "ball_vel": 3}


def _find_pingpong_project(configured: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    env = os.environ.get("LITEARM_PROJECT_DIR", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    for root in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in root.parents:
            candidates.append(parent / "litearm-pingpong-sim2real" / "litearm-pingpong")
            candidates.append(parent / "litearm-pingpong")
            candidates.append(parent)
    for candidate in candidates:
        for base in (candidate, candidate / "litearm-pingpong"):
            if (base / "real" / "litearm_deploy_bounce.py").is_file():
                return base.resolve()
    raise RuntimeError(
        "could not locate litearm-pingpong project for the real ball tracker; "
        "set observations.ball.config.project_dir or LITEARM_PROJECT_DIR"
    )


def _load_deploy_module(project_dir: str | Path | None):
    project = _find_pingpong_project(project_dir)
    for path in (project / "real", project / "source"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import importlib

    if "litearm_deploy_bounce" not in sys.modules:
        # deploy_bounce pulls in the real driver module; import it lazily from project.
        pass
    deploy = importlib.import_module("litearm_deploy_bounce")  # type: ignore
    driver_mod = importlib.import_module("litearm_driver")  # type: ignore
    return project, deploy, driver_mod


class SimBallObservationProvider(BaseObservationProvider):
    name = "ball"
    auto = True

    def __init__(self) -> None:
        self.driver = None
        self.clock = time.monotonic
        self.config: dict[str, Any] = {}
        self._qpos_index = 7
        self._qvel_index = 7
        self._ready_center = np.array([0.44, 0.0, 0.36], dtype=np.float64)
        self._drop_height_m = 0.25
        self._drop_velocity = None
        self._prev_pos: np.ndarray | None = None
        self._prev_t: float | None = None
        self._last_vel = np.zeros(3, dtype=np.float64)

    def open(self, ctx: ObservationContext) -> None:
        super().open(ctx)
        self.driver = ctx.driver
        self.clock = ctx.clock
        cfg = ctx.config or {}
        self._qpos_index = int(cfg.get("ball_qpos_index", cfg.get("ball_qpos_adr", 7)))
        self._qvel_index = int(cfg.get("ball_qvel_index", cfg.get("ball_qvel_adr", self._qpos_index)))
        if cfg.get("ready_center") is not None:
            self._ready_center = np.asarray(cfg["ready_center"], dtype=np.float64).reshape(3)
        elif getattr(ctx.cfg, "station", None) is not None and getattr(ctx.cfg.station, "ready_center", None):
            self._ready_center = np.asarray(ctx.cfg.station.ready_center, dtype=np.float64).reshape(3)
        self._drop_height_m = float(cfg.get("drop_height_m", 0.25))
        vel = cfg.get("drop_velocity")
        self._drop_velocity = None if vel is None else np.asarray(vel, dtype=np.float64).reshape(3)

    def provides(self) -> Mapping[str, int]:
        return dict(BALL_WIDTHS)

    def _extract_snapshot(self, snapshot: Any, now: float) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
        pos = vel = None
        timestamp = None
        if isinstance(snapshot, Mapping):
            if snapshot.get("ball_pos") is not None:
                pos = np.asarray(snapshot["ball_pos"], dtype=np.float64).reshape(3)
            if snapshot.get("ball_vel") is not None:
                vel = np.asarray(snapshot["ball_vel"], dtype=np.float64).reshape(3)
            if snapshot.get("time") is not None:
                timestamp = float(snapshot["time"])
        elif isinstance(snapshot, (tuple, list)):
            if len(snapshot) == 4:
                _model, qpos, qvel, sim_time = snapshot
                qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
                qvel = np.asarray(qvel, dtype=np.float64).reshape(-1) if qvel is not None else np.zeros(0)
                if qpos.size >= self._qpos_index + 3:
                    pos = qpos[self._qpos_index : self._qpos_index + 3].copy()
                if qvel.size >= self._qvel_index + 3:
                    vel = qvel[self._qvel_index : self._qvel_index + 3].copy()
                if sim_time is not None:
                    timestamp = float(sim_time)
            elif len(snapshot) == 2:
                pos = np.asarray(snapshot[0], dtype=np.float64).reshape(3)
                vel = np.asarray(snapshot[1], dtype=np.float64).reshape(3)
        elif snapshot is not None:
            if hasattr(snapshot, "qpos") and hasattr(snapshot, "qvel"):
                qpos = np.asarray(snapshot.qpos, dtype=np.float64).reshape(-1)
                qvel = np.asarray(snapshot.qvel, dtype=np.float64).reshape(-1)
                if qpos.size >= self._qpos_index + 3:
                    pos = qpos[self._qpos_index : self._qpos_index + 3].copy()
                if qvel.size >= self._qvel_index + 3:
                    vel = qvel[self._qvel_index : self._qvel_index + 3].copy()
            elif hasattr(snapshot, "ball_pos"):
                pos = np.asarray(snapshot.ball_pos, dtype=np.float64).reshape(3)
                if hasattr(snapshot, "ball_vel"):
                    vel = np.asarray(snapshot.ball_vel, dtype=np.float64).reshape(3)
        if pos is not None and vel is None:
            # Integrate velocity from successive positions when the snapshot has none.
            if self._prev_pos is not None and self._prev_t is not None and now > self._prev_t:
                vel = (pos - self._prev_pos) / (now - self._prev_t)
            else:
                vel = self._last_vel.copy()
        if pos is not None:
            self._prev_pos = pos.copy()
            self._prev_t = now
            if vel is not None:
                self._last_vel = np.asarray(vel, dtype=np.float64).copy()
        return pos, vel, timestamp

    def read(self, parts: set[str], *, now: float) -> dict[str, ObservationSample | None]:
        out: dict[str, ObservationSample | None] = {name: None for name in parts}
        if self.driver is None:
            return out
        snapshot = self.driver.scene_snapshot() if hasattr(self.driver, "scene_snapshot") else None
        pos, vel, _ts = self._extract_snapshot(snapshot, now)
        if pos is None or vel is None:
            return out
        if "ball_pos" in parts:
            out["ball_pos"] = ObservationSample(value=pos.copy(), timestamp=now, age_s=0.0)
        if "ball_vel" in parts:
            out["ball_vel"] = ObservationSample(value=vel.copy(), timestamp=now, age_s=0.0)
        return out

    def reset_episode(self) -> bool:
        driver = self.driver
        if driver is None or bool(getattr(driver, "read_only", False)):
            return False
        setter = getattr(driver, "scene_set_body_state", None)
        if not callable(setter):
            return False
        pos = self._ready_center + np.array([0.0, 0.0, self._drop_height_m], dtype=np.float64)
        try:
            return bool(
                setter(
                    "ball",
                    pos,
                    None if self._drop_velocity is None else self._drop_velocity.copy(),
                )
            )
        except Exception:  # noqa: BLE001 - an unavailable scene reset is non-fatal
            return False


class RealBallObservationProvider(BaseObservationProvider):
    name = "ball"

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.ctx: ObservationContext | None = None
        self._deploy = None
        self._driver_mod = None
        self._src = None
        self._pose = None
        self._level_offset = np.zeros(7, dtype=np.float64)
        self._pad_hist = None
        self._track = None
        self._closed = False
        self._last_ekf_age = float("inf")

    def open(self, ctx: ObservationContext) -> None:
        super().open(ctx)
        self.ctx = ctx
        cfg = ctx.config or {}
        self.config = dict(cfg)
        project, deploy, driver_mod = _load_deploy_module(cfg.get("project_dir"))
        self._deploy = deploy
        self._driver_mod = driver_mod
        calib_file = cfg.get("calib_file") or ""
        pose, _limits = driver_mod.load_model_pose()
        self._pose = pose
        if cfg.get("check_calibration", True):
            calib_path = (
                Path(str(calib_file)).expanduser()
                if calib_file
                else Path(deploy.CALIB_FILE)
            )
            deploy.check_camera_calibration(calib_path)
        if calib_file:
            try:
                self._level_offset = driver_mod.load_level_offset(
                    Path(str(calib_file)).expanduser(), pose.ready
                )
            except Exception:
                self._level_offset = np.zeros(7, dtype=np.float64)
        else:
            self._level_offset = np.zeros(7, dtype=np.float64)
        if self._level_offset.shape != (7,):
            self._level_offset = np.zeros(7, dtype=np.float64)
        udp_port = int(cfg.get("udp_port", 9870))
        self._src = deploy.UdpBallSource(udp_port)
        self._pad_hist = deploy.PaddleHistory(pose, self._level_offset)
        self._track = None
        self._closed = False

    def provides(self) -> Mapping[str, int]:
        return dict(BALL_WIDTHS)

    def _push_paddle(self, wall_now: float) -> None:
        driver = self.ctx.driver if self.ctx is not None else None
        if driver is None or self._pad_hist is None:
            return
        try:
            if hasattr(driver, "read_actuation"):
                _, pos, _ = driver.read_actuation()
                q = np.asarray(pos, dtype=np.float64).reshape(-1)[:7]
            else:
                _, q, _ = driver.state()
        except Exception:  # noqa: BLE001
            return
        self._pad_hist.push(wall_now, q)

    def read(self, parts: set[str], *, now: float) -> dict[str, ObservationSample | None]:
        out: dict[str, ObservationSample | None] = {name: None for name in parts}
        if self._src is None or self._deploy is None:
            return out
        wall = time.time()
        deploy = self._deploy
        self._push_paddle(wall)
        if self._track is None:
            drop_vxy = self.config.get("drop_vxy_max", deploy.DEFAULT_DROP_VXY_MAX)
            self._track = deploy.BounceTrack(
                wall,
                self._pad_hist.at,
                meas_sigma_mm=float(self.config.get("meas_sigma_mm", deploy.DEFAULT_MEAS_SIGMA_MM)),
                ray_sigma_mm=float(self.config.get("ray_sigma_mm", deploy.DEFAULT_RAY_SIGMA_MM)),
                drop_vxy_max=drop_vxy,
            )
        track = self._track
        try:
            batch = self._src.poll()
        except Exception:  # noqa: BLE001
            batch = []
        prev_hits = track.hits
        for t_m, p_m, ray, _frame, cands in batch:
            if cands is not None:
                picked = track.choose_active_candidate(wall, t_m, cands)
                if picked is None:
                    continue
                p_m, ray = picked
            if p_m is not None:
                track.update(wall, t_m, p_m, ray, active=True)
        ekf = track.ekf
        if not ekf.initialized:
            return out
        age = max(0.0, wall - float(ekf.last_meas_t))
        self._last_ekf_age = age
        if age > float(deploy.BALL_LOST_TIMEOUT):
            return out
        bpos, bvel = ekf.query(wall, self._pad_hist.at)
        ts = wall - age
        if "ball_pos" in parts:
            out["ball_pos"] = ObservationSample(
                value=np.asarray(bpos, dtype=np.float64), timestamp=ts, age_s=age
            )
        if "ball_vel" in parts:
            out["ball_vel"] = ObservationSample(
                value=np.asarray(bvel, dtype=np.float64), timestamp=ts, age_s=age
            )
        return out

    def reset_episode(self) -> bool:
        return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        src = self._src
        self._src = None
        if src is not None:
            try:
                src.close()
            except Exception:  # noqa: BLE001
                pass


class DormantBallObservationProvider(BaseObservationProvider):
    """Auto-discovered placeholder when no simulation scene has a ball."""

    name = "ball"
    auto = True

    def provides(self) -> Mapping[str, int]:
        return {}

    def read(self, parts: set[str], *, now: float) -> dict[str, ObservationSample | None]:
        return {name: None for name in parts}


def _driver_has_scene(driver: Any) -> bool:
    if driver is None or not hasattr(driver, "scene_snapshot"):
        return False
    try:
        snapshot = driver.scene_snapshot()
    except Exception:  # noqa: BLE001
        return False
    if snapshot is None:
        return False
    if isinstance(snapshot, Mapping):
        return snapshot.get("ball_pos") is not None or "qpos" in snapshot
    if isinstance(snapshot, (tuple, list)):
        return len(snapshot) >= 2
    return hasattr(snapshot, "qpos") or hasattr(snapshot, "ball_pos")


def create(ctx: ObservationContext) -> BaseObservationProvider:
    """Entry point factory for ``ball`` / ``litearm-ball-tracker``."""
    mode = str((ctx.config or {}).get("mode", "auto") or "auto").lower()
    if mode in ("real",):
        provider = RealBallObservationProvider()
        provider.name = ctx.plugin or "ball"
        return provider
    if mode in ("mujoco", "sim", "simulation"):
        provider = SimBallObservationProvider()
        provider.name = ctx.plugin or "ball"
        provider.auto = not ctx.auto
        return provider
    if _driver_has_scene(ctx.driver):
        provider = SimBallObservationProvider()
        provider.name = ctx.plugin or "ball"
        provider.auto = not ctx.auto
        return provider
    provider = DormantBallObservationProvider()
    provider.name = ctx.plugin or "ball"
    return provider


create.auto = True  # type: ignore[attr-defined]

__all__ = [
    "BALL_WIDTHS",
    "DormantBallObservationProvider",
    "RealBallObservationProvider",
    "SimBallObservationProvider",
    "create",
]
