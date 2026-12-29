"""7-DOF LiteArm SE hardware driver (real STM32 firmware via the sdk/ submodule package).

RealLiteArmDriver - physical LiteArm SE via Litearm-SDK (`joint_follow` with firmware gravity
                    compensation at 100 Hz, optional `send_mit_all` fallback).

Safety invariants (enforced in RealLiteArmDriver):
  1. Never command raw large single-step jumps: ramp_to() uses minimum-jerk interpolation capped
     at <= 0.50 rad/s, and the inner 100 Hz loop slew-limits every step to max_joint_speed * dt.
  2. Strict joint-limit intersection between model safe limits and firmware soft limits.
  3. Dedicated 100 Hz background heartbeat keeps the firmware 0.10 s watchdog alive.
  4. Runtime fault / runaway-speed / tracking-error guard freezes target at measured q on fault.
  5. Drop-proof teardown: shutdown() / SIGINT / SIGTERM smoothly parks back to the recorded
     safe start/park pose (<= 0.35 rad/s) before stopping the loop and calling arm.disable().
"""

from __future__ import annotations

import json
import signal
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .geometry import paddle as arm_cfg

CONTROL_DT = arm_cfg.CONTROL_DT
NUM_JOINTS = len(arm_cfg.JOINT_NAMES)  # 7


class FiniteDiffVelocity:
    """Joint velocity from successive position samples + first-order low-pass filter."""

    def __init__(self, n: int, cutoff_hz: float = 40.0):
        self.cutoff_hz = cutoff_hz
        self.q_prev: np.ndarray | None = None
        self.t_prev: float | None = None
        self.v = np.zeros(n)

    def update(self, q: np.ndarray, t: float) -> np.ndarray:
        if self.q_prev is not None and self.t_prev is not None and t > self.t_prev:
            dt = t - self.t_prev
            raw = (q - self.q_prev) / dt
            a = dt / (dt + 1.0 / (2.0 * np.pi * self.cutoff_hz))
            self.v = self.v + a * (raw - self.v)
        self.q_prev = np.array(q, dtype=np.float64)
        self.t_prev = t
        return self.v.copy()

# Safe bring-up / deployment ceilings (rad/s).
MAX_RAMP_SPEED = 0.50
DEFAULT_RAMP_SPEED = 0.35
DEFAULT_DEPLOY_SPEED = 0.75  # conservative first-real-test cap; training ceiling is 1.0 rad/s
MAX_DEPLOY_SPEED = arm_cfg.MAX_SPEED  # 1.0 rad/s
MAX_MEASURED_SPEED = arm_cfg.MAX_MEASURED_SPEED  # rad/s safety watchdog on measured joint speed
MAX_TRACKING_ERROR = 0.35  # rad safety watchdog on |q - sent|

# Calibrated end-effector payload relative to ee_link flange (m):
# Stage 0 read-only G(q) check confirmed the firmware dynamics model (`override=1`) models the bare arm
# without LiteGrip or paddle, so `set_payload` must include BOTH LiteGrip (0.5772 kg, z=+55.2 mm) and
# the penhold paddle (0.1391 kg, z=+224.0 mm) combined: 0.7163 kg at (0, 0, +88.0 mm) in ee_link frame.
PADDLE_ONLY_MASS_KG = arm_cfg.FACE_MASS + arm_cfg.HANDLE_MASS  # 0.1391 kg
PADDLE_ONLY_COM_EE = (0.0, 0.0, 0.0641 + 0.0665 + (arm_cfg.HANDLE_BUTT_X + 0.13435))
PADDLE_PAYLOAD_MASS_KG = 0.7163
PADDLE_PAYLOAD_COM_EE = (0.0, 0.0, 0.0880)


LEVEL_TOLERANCE_DEG = 0.20


def tilt_deg(normal: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(np.linalg.norm(normal[:2]), normal[2])))


def level_ready(driver, pose, level_offset: np.ndarray) -> np.ndarray:
    """Trim only the empty Ready target, using settled joint feedback on every attempt."""
    trim = np.zeros(2)
    target = pose.ready.copy()
    for attempt in range(6):
        goal = target - level_offset
        driver.ramp_to(goal, max_vel=DEFAULT_RAMP_SPEED if attempt == 0 else 0.05, settle_s=0.3)
        normals = []
        for _ in range(10):
            driver.command(goal)
            driver.tick()
            _, measured, _ = driver.state()
            normals.append(pose.face(measured + level_offset)[1][:, 2])
        worst = max(tilt_deg(n) for n in normals)
        print(f"Ready 空拍调平 {attempt + 1}，最大倾角 {worst:.3f}°", flush=True)
        if worst <= LEVEL_TOLERANCE_DEG:
            return goal
        trim -= 0.8 * np.mean(normals, axis=0)[:2]
        if np.linalg.norm(trim) > np.radians(1.5):
            break
        target = pose.target(target, trim)
        if np.max(np.abs(target - pose.ready)) > 0.03:
            break
    raise RuntimeError("空拍调平未通过，请检查夹持、安装与水平标定。")


def import_litearm_sdk():
    """Import the LiteArm SDK installed from the repo's ``sdk/`` submodule (repo ``make sdk``)."""
    try:
        import litearm  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "LiteArm SDK (litearm) is not installed. Run `make sdk` at the litearm-station "
            "repo root (git submodule update --init --recursive && "
            "pip install ./sdk/litearm-python ./sdk/litegrip-python)."
        ) from exc
    return litearm


def load_level_offset(path: Path, ready: np.ndarray) -> np.ndarray:
    """Level trims are relative to the exact Ready branch used when recording."""
    if not path.exists():
        return np.zeros(NUM_JOINTS)
    data = json.loads(path.read_text())
    offset = np.asarray(data["level_offset_rad"], dtype=float)
    saved = np.asarray(data.get("ready_rad", []), dtype=float)
    if offset.shape != ready.shape or not np.isfinite(offset).all():
        raise ValueError(f"Invalid level offset in {path}")
    if saved.shape != ready.shape or not np.allclose(saved, ready, atol=1e-4, rtol=0):
        raise ValueError(f"Ready mismatch in {path}. Re-level the Rx180 paddle before use.")
    return offset


def load_model_pose() -> tuple[arm_cfg.LiteArmPose, np.ndarray]:
    """Load exact 7-DOF joint limits from the LiteArm URDF and build the Plan A LiteArmPose."""
    root = ET.parse(arm_cfg.URDF).getroot()
    by_name: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        lim = joint.find("limit")
        if lim is not None:
            by_name[joint.attrib["name"]] = (float(lim.attrib["lower"]), float(lim.attrib["upper"]))
    limits = np.array([by_name[name] for name in arm_cfg.JOINT_NAMES], dtype=float)
    return arm_cfg.LiteArmPose(limits), limits


class LiteArmBaseDriver:
    """Common 7-DOF interface for the LiteArm hardware driver."""

    def __init__(self, joint_limits: np.ndarray, max_joint_speed: float = DEFAULT_DEPLOY_SPEED):
        if not 0 < max_joint_speed <= MAX_DEPLOY_SPEED + 1e-9:
            raise ValueError(f"max_joint_speed={max_joint_speed} must be in (0, {MAX_DEPLOY_SPEED}]")
        self.joint_limits = np.asarray(joint_limits, dtype=float)
        if self.joint_limits.shape != (NUM_JOINTS, 2):
            raise ValueError(f"Expected ({NUM_JOINTS}, 2) joint_limits, got {self.joint_limits.shape}")
        self.max_joint_speed = float(max_joint_speed)
        self._next_tick: Optional[float] = None
        self.overruns = 0
        self._target: Optional[np.ndarray] = None
        self._park_pose: Optional[np.ndarray] = None
        self._fault_reason: Optional[str] = None

    def start(self) -> None: ...
    def state(self) -> tuple[float, np.ndarray, np.ndarray]: ...
    def command(self, q_target: np.ndarray) -> None: ...
    def _command_raw(self, q_target: np.ndarray) -> None:
        self.command(q_target)
    def tick(self) -> None: ...
    def shutdown(self) -> None: ...

    @property
    def fault_reason(self) -> Optional[str]:
        return self._fault_reason

    def _clamp(self, q: np.ndarray) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        if arr.shape != (NUM_JOINTS,) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid 7-DOF joint target: {arr}")
        return np.clip(arr, self.joint_limits[:, 0], self.joint_limits[:, 1])

    def set_park_pose(self, q_park: np.ndarray) -> None:
        self._park_pose = self._clamp(q_park)

    def ramp_to(self, q_goal: np.ndarray, max_vel: float = DEFAULT_RAMP_SPEED, settle_s: float = 0.4) -> None:
        """Smooth minimum-jerk trajectory with zero endpoint velocity, capped at <= MAX_RAMP_SPEED."""
        vel = float(min(max_vel, MAX_RAMP_SPEED, self.max_joint_speed))
        if vel <= 0:
            raise ValueError(f"Invalid ramp speed: {vel}")
        q0 = self._target.copy() if self._target is not None else self.state()[1].copy()
        q_goal = self._clamp(q_goal)
        dq = q_goal - q0
        max_delta = float(np.max(np.abs(dq)))
        duration = max(0.5, 1.875 * max_delta / vel) if max_delta > 1e-4 else 0.2
        steps = max(1, int(np.ceil(duration / CONTROL_DT)))
        # Allow smooth monotonic exit if q0 starts slightly outside the operational window (e.g. folded rest stop).
        ramp_lo = np.minimum(self.joint_limits[:, 0], q0)
        ramp_hi = np.maximum(self.joint_limits[:, 1], q0)
        for i in range(1, steps + 1):
            if self._fault_reason is not None:
                raise RuntimeError(f"Aborted ramp_to due to driver fault: {self._fault_reason}")
            s = i / steps
            blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            q_step = np.clip(q0 + dq * blend, ramp_lo, ramp_hi)
            self._command_raw(q_step)
            self.tick()
        for _ in range(max(1, int(round(settle_s / CONTROL_DT)))):
            if self._fault_reason is not None:
                raise RuntimeError(f"Aborted settle due to driver fault: {self._fault_reason}")
            self.command(q_goal)
            self.tick()

    def __enter__(self) -> "LiteArmBaseDriver":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.shutdown()
        return False


class RealLiteArmDriver(LiteArmBaseDriver):
    """Physical LiteArm SE driver using firmware `joint_follow()` (gravity-compensated MIT loop)."""

    def __init__(
        self,
        port: Optional[str] = None,
        max_joint_speed: float = DEFAULT_DEPLOY_SPEED,
        loop_hz: float = 100.0,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        park_pose: Optional[np.ndarray] = None,
        allow_mit_fallback: bool = True,
        force_mit: bool = False,
        set_paddle_payload: bool = False,
        transport_factory: Optional[Callable] = None,
        motion_check: Optional[Callable] = None,
    ):
        pose, model_limits = load_model_pose()
        super().__init__(pose.window, max_joint_speed=max_joint_speed)
        self.pose = pose
        self._model_limits = model_limits
        self.port = port
        self.loop_hz = float(max(loop_hz, 25.0))  # well above firmware 10 Hz watchdog
        self._kp_override = None if kp is None else np.asarray(kp, dtype=float)
        self._kd_override = None if kd is None else np.asarray(kd, dtype=float)
        self.kp_scale = float(kp_scale)
        self.kd_scale = float(kd_scale)
        self._requested_park = None if park_pose is None else np.asarray(park_pose, dtype=float)
        self.allow_mit_fallback = bool(allow_mit_fallback)
        self.force_mit = bool(force_mit)
        self.set_paddle_payload = bool(set_paddle_payload)
        self._transport_factory = transport_factory
        self.motion_check = motion_check

        self._sdk = import_litearm_sdk()
        self.arm = None
        self.firmware = ""
        self.kp = np.zeros(NUM_JOINTS)
        self.kd = np.zeros(NUM_JOINTS)
        self.tau_max = np.zeros(NUM_JOINTS)
        self._use_mit = False

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sent: Optional[np.ndarray] = None
        self._q = np.zeros(NUM_JOINTS)
        self._dq = np.zeros(NUM_JOINTS)
        self._tau = np.zeros(NUM_JOINTS)
        self._t = 0.0
        self._vel = FiniteDiffVelocity(NUM_JOINTS)
        self._started = False
        self._parking = False
        self._q_start: Optional[np.ndarray] = None
        self._prev_sigint = None
        self._prev_sigterm = None
        self.comm_errors = 0
        self.loop_ticks = 0

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle(signum, frame):
            raise KeyboardInterrupt(f"Received signal {signum}")

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)

    def _restore_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
            self._prev_sigint = None
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._prev_sigterm = None

    def start(self) -> None:
        if self._started:
            return
        ArmCls = self._sdk.Arm
        kwargs = {"move_timeout": 15.0}
        if self._transport_factory is not None:
            kwargs["transport_factory"] = self._transport_factory
        self.arm = ArmCls(port=self.port, **kwargs)
        self.arm.connect(self.port)
        try:
            if self.arm.n != NUM_JOINTS:
                raise RuntimeError(f"Expected 7-DOF LiteArm, got n={self.arm.n} (firmware={self.arm.firmware})")
            self.firmware = str(self.arm.firmware)
            msg = self.arm.get_status_now(timeout=1.0)
            st = msg.value
            if st is None or len(st.q) != NUM_JOINTS:
                raise RuntimeError("Failed to read initial 7-DOF state frame from LiteArm")
            if st.fault_axes:
                raise RuntimeError(f"Active joint fault(s) on axes {st.fault_axes}; clear/inspect before enabling")

            # Read firmware factory joint params (kp, kd, tau_max, soft limits).
            jparams = self.arm.params.all_joint_params()
            fw_kp = np.array([p.kp for p in jparams], dtype=float)
            fw_kd = np.array([p.kd for p in jparams], dtype=float)
            fw_tau = np.array([p.tau_max for p in jparams], dtype=float)
            fw_lo = np.array([p.q_min for p in jparams], dtype=float)
            fw_hi = np.array([p.q_max for p in jparams], dtype=float)

            # Intersect firmware soft limits with model safe window (keep small 0.02 rad safety margin).
            lo = np.maximum(self.joint_limits[:, 0], fw_lo + 0.02)
            hi = np.minimum(self.joint_limits[:, 1], fw_hi - 0.02)
            if np.any(lo >= hi):
                raise RuntimeError(f"Empty safe joint limit intersection: lo={lo}, hi={hi}")
            self.joint_limits = np.column_stack((lo, hi))

            self.kp = (fw_kp * self.kp_scale) if self._kp_override is None else self._kp_override.copy()
            self.kd = (fw_kd * self.kd_scale) if self._kd_override is None else self._kd_override.copy()
            self.tau_max = fw_tau

            q0 = np.asarray(st.q, dtype=float)
            dq0 = np.asarray(st.dq, dtype=float)
            if not np.isfinite(q0).all():
                raise RuntimeError(f"Non-finite initial joint angles: {q0}")

            # Park defaults to the exact safe starting pose the arm was found in (clamped to limits).
            self._q_start = q0.copy()
            park = self._requested_park if self._requested_park is not None else q0
            self._park_pose = np.clip(park, fw_lo + 0.02, fw_hi - 0.02)

            if self.set_paddle_payload:
                print(f"[litearm] writing RAM payload (LiteGrip+paddle): mass={PADDLE_PAYLOAD_MASS_KG:.4f} kg, "
                      f"com={np.round(PADDLE_PAYLOAD_COM_EE, 4)} m (ee_link frame)")
                self.arm.set_payload(PADDLE_PAYLOAD_MASS_KG, PADDLE_PAYLOAD_COM_EE)

            print(f"[litearm] connected {self.firmware}, q0={np.round(q0, 3)} rad")
            print(f"[litearm] gains kp={np.round(self.kp, 1)}, kd={np.round(self.kd, 2)}, "
                  f"max_speed={self.max_joint_speed:.2f} rad/s, loop={self.loop_hz:.0f} Hz")

            if self.motion_check is not None:
                self.motion_check()
            self.arm.enable()
            now = time.perf_counter()
            self._q = q0.copy()
            self._dq = dq0.copy()
            self._tau = np.asarray(st.tau, dtype=float)
            self._t = now
            self._vel.update(q0, now)
            self._target = q0.copy()
            self._sent = q0.copy()
            self._use_mit = self.force_mit
            self._fault_reason = None

            # Verify one control frame before starting background heartbeat.
            self._send_control_frame(self._sent, self._q)

            self._stop_event.clear()
            self._thread = threading.Thread(target=self._heartbeat_loop, name="litearm-follow", daemon=True)
            self._thread.start()
            self._started = True
            self._next_tick = time.perf_counter()
            self._install_signal_handlers()
        except Exception:
            try:
                self.arm.disable()
            except Exception:
                pass
            try:
                self.arm.close()
            except Exception:
                pass
            self.arm = None
            raise

    def _send_control_frame(self, q_cmd: np.ndarray, q_meas: np.ndarray) -> None:
        zeros = [0.0] * NUM_JOINTS
        kp_l = self.kp.tolist()
        kd_l = self.kd.tolist()
        q_l = q_cmd.tolist()
        if not self._use_mit:
            try:
                self.arm.joint_follow(q_l, zeros, kp_l, kd_l)
                return
            except self._sdk.UnsupportedByFirmwareError:
                if not self.allow_mit_fallback:
                    raise
                print("[litearm] firmware lacks joint_follow; falling back to send_mit_all + gravity", flush=True)
                self._use_mit = True
        g_msg = self.arm.model.get_gravity(q_meas.tolist(), timeout=0.2)
        tau_ff = list(g_msg.value) if g_msg.value is not None else zeros
        self.arm.send_mit_all(q_l, zeros, kp_l, kd_l, tau_ff)

    def _heartbeat_loop(self) -> None:
        dt = 1.0 / self.loop_hz
        next_t = time.perf_counter()
        while not self._stop_event.is_set():
            now = time.perf_counter()
            try:
                msg = self.arm.get_state(refresh=False)
                st = msg.value
                if st is not None and len(st.q) == NUM_JOINTS:
                    q = np.asarray(st.q, dtype=float)
                    dq = np.asarray(st.dq, dtype=float)
                    tau = np.asarray(st.tau, dtype=float)
                    if st.fault_axes:
                        self._fault_reason = f"firmware joint fault on axes {st.fault_axes}"
                    elif float(np.max(np.abs(dq))) > MAX_MEASURED_SPEED:
                        self._fault_reason = f"measured speed {np.max(np.abs(dq)):.2f} > {MAX_MEASURED_SPEED} rad/s"
                    elif self._sent is not None and float(np.max(np.abs(q - self._sent))) > MAX_TRACKING_ERROR:
                        self._fault_reason = f"tracking error {np.max(np.abs(q - self._sent)):.3f} > {MAX_TRACKING_ERROR} rad"
                    with self._lock:
                        self._q = q
                        self._dq = dq
                        self._tau = tau
                        self._t = now

                with self._lock:
                    q_cur = self._q.copy()
                    hold_cur = (self._fault_reason is not None) and (not self._parking)
                    goal = q_cur if hold_cur else self._target.copy()
                    step = self.max_joint_speed * dt
                    self._sent = self._sent + np.clip(goal - self._sent, -step, step)
                    q_send = self._sent.copy()

                self._send_control_frame(q_send, q_cur)
                self.loop_ticks += 1
            except Exception as exc:
                self.comm_errors += 1
                if self.comm_errors >= 5 and self._fault_reason is None:
                    self._fault_reason = f"comm error ({self.comm_errors}x): {exc}"

            next_t += dt
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)
            elif sleep_s < -dt:
                next_t = time.perf_counter()

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        with self._lock:
            return self._t, self._q.copy(), self._dq.copy()

    def torques(self) -> np.ndarray:
        with self._lock:
            return self._tau.copy()

    def command(self, q_target: np.ndarray) -> None:
        if self._fault_reason is not None:
            raise RuntimeError(f"Driver fault active: {self._fault_reason}")
        clamped = self._clamp(q_target)
        with self._lock:
            self._target = clamped

    def _command_raw(self, q_target: np.ndarray) -> None:
        if self._fault_reason is not None:
            raise RuntimeError(f"Driver fault active: {self._fault_reason}")
        arr = np.asarray(q_target, dtype=float)
        if arr.shape != (NUM_JOINTS,) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid 7-DOF joint target: {arr}")
        with self._lock:
            self._target = arr.copy()

    def tick(self) -> None:
        if self.motion_check is not None:
            self.motion_check()
        if self._next_tick is None:
            self._next_tick = time.perf_counter()
        self._next_tick += CONTROL_DT
        delay = self._next_tick - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self.overruns += 1
            if delay < -CONTROL_DT:
                self._next_tick = time.perf_counter()

    def _safe_park_before_disable(self) -> None:
        """Guard-proof park from current actual joint position at <= 0.35 rad/s before disabling."""
        if self._park_pose is None or self.arm is None:
            return
        if self._fault_reason is not None and "firmware joint fault" in self._fault_reason:
            print(f"[litearm] skipping park due to firmware fault: {self._fault_reason}", flush=True)
            return
        try:
            _, q_now, _ = self.state()
            q_park = self._park_pose.copy()
            max_delta = float(np.max(np.abs(q_park - q_now)))
            if max_delta < 0.02:
                return
            park_speed = min(DEFAULT_RAMP_SPEED, self.max_joint_speed)
            print(f"[litearm] smoothly parking ({max_delta:.2f} rad at <= {park_speed} rad/s) ...", flush=True)
            with self._lock:
                self._parking = True
                self._sent = q_now.copy()
                self._target = q_now.copy()
            duration = max(0.5, 1.875 * max_delta / park_speed)
            steps = max(1, int(np.ceil(duration / CONTROL_DT)))
            t_next = time.perf_counter()
            for i in range(1, steps + 1):
                s = i / steps
                blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                with self._lock:
                    self._target = q_now + (q_park - q_now) * blend
                t_next += CONTROL_DT
                time.sleep(max(0.0, t_next - time.perf_counter()))
            for _ in range(int(round(0.4 / CONTROL_DT))):
                with self._lock:
                    self._target = q_park.copy()
                t_next += CONTROL_DT
                time.sleep(max(0.0, t_next - time.perf_counter()))
        except Exception as exc:
            print(f"[litearm] warning during safe park: {exc}", flush=True)

    def shutdown(self) -> None:
        if not self._started:
            return
        try:
            self._safe_park_before_disable()
        finally:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=1.5)
                self._thread = None
            if self.arm is not None:
                try:
                    self.arm.disable()
                except Exception as exc:
                    print(f"[litearm] disable warning: {exc}", flush=True)
                try:
                    self.arm.close()
                except Exception as exc:
                    print(f"[litearm] close warning: {exc}", flush=True)
                self.arm = None
            self._started = False
            self._restore_signal_handlers()
            print(f"[litearm] disabled and closed (ticks={self.loop_ticks}, overruns={self.overruns}, "
                  f"comm_errors={self.comm_errors})", flush=True)
