"""Inference communication layer: platform-backed drop-in for ``NumpyMLPPolicy``.

``RemoteBouncePolicy(obs[27]) -> raw_action[7]`` has the same call contract as
``rebot_lab.policy_io.NumpyMLPPolicy``. It turns the 27-dim observation built by
``litearm_deploy_bounce.py`` back into the five named state parts the platform
model expects, calls ``dreamlabs-client`` -> inference ``/v1/get_action`` ->
``litearm_pingpong`` provider -> model-online ``/act``, and returns the raw
7-dim ``bounce_action``.

obs layout (see run_mujoco_episodes / run_real_episodes)::

    obs[0:7]   = q - ready
    obs[7:14]  = dq
    obs[14:17] = ball_pos - READY_CENTER
    obs[17:20] = ball_vel
    obs[20:27] = last_raw_action

model-online subtracts its own offsets (``ready`` and ``READY_CENTER``) from
``arm_q`` and ``ball_pos``, so the client must restore the absolute quantities
before sending; otherwise the offset is applied twice.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import settings as _settings

OBS_DIM = 27
ACTION_DIM = 7
ACTION_KEY = "action.bounce_action"


class PolicyError(Exception):
    """Base error raised by RemoteBouncePolicy."""


class PolicyUnavailable(PolicyError):
    """Retryable failure exhausted (timeout / server error / protocol error)."""


class PolicyFatal(PolicyError):
    """Non-retryable failure (auth, bad request, bad config, malformed action)."""


@dataclass
class PolicyStats:
    requests: int = 0
    retries: int = 0
    session_expired: int = 0
    failures: int = 0
    deadline_misses: int = 0
    rtt_ms: list[float] = field(default_factory=list)
    last_error: str = ""
    _deadline_ms: float = 20.0

    def record_rtt(self, rtt_ms: float) -> None:
        self.rtt_ms.append(float(rtt_ms))
        self.requests += 1
        if rtt_ms > self._deadline_ms:
            self.deadline_misses += 1

    def snapshot(self) -> dict:
        return {
            "requests": self.requests,
            "retries": self.retries,
            "session_expired": self.session_expired,
            "failures": self.failures,
            "deadline_misses": self.deadline_misses,
            "n_rtt": len(self.rtt_ms),
            "rtt_offset": self.requests,
        }

    @staticmethod
    def _percentile(sorted_values: list[float], q: float) -> float:
        if not sorted_values:
            return 0.0
        if len(sorted_values) == 1:
            return sorted_values[0]
        pos = (len(sorted_values) - 1) * q
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        if lo == hi:
            return sorted_values[lo]
        return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)

    def summary(self, since: dict | None = None) -> dict:
        """Aggregate stats, optionally only the samples added after ``since``."""
        offset = 0 if since is None else int(since.get("rtt_offset", 0))
        values = sorted(self.rtt_ms[offset:])
        requests = self.requests - (0 if since is None else int(since.get("requests", 0)))
        misses = self.deadline_misses - (0 if since is None else int(since.get("deadline_misses", 0)))
        return {
            "requests": requests,
            "retries": self.retries - (0 if since is None else int(since.get("retries", 0))),
            "session_expired": self.session_expired - (0 if since is None else int(since.get("session_expired", 0))),
            "failures": self.failures - (0 if since is None else int(since.get("failures", 0))),
            "rtt_p50_ms": round(self._percentile(values, 0.50), 3),
            "rtt_p95_ms": round(self._percentile(values, 0.95), 3),
            "rtt_max_ms": round(values[-1], 3) if values else 0.0,
            "deadline_miss_pct": round(100.0 * misses / requests, 2) if requests else 0.0,
            "last_error": self.last_error,
        }


class RemoteBouncePolicy:
    """``obs[27] -> raw_action[7]`` backed by the platform inference chain."""

    def __init__(self, cfg: _settings.Settings, ready: np.ndarray, ready_center: np.ndarray):
        self.cfg = cfg
        self.ready = np.asarray(ready, dtype=np.float64).reshape(7)
        self.ready_center = np.asarray(ready_center, dtype=np.float64).reshape(3)
        self.stats = PolicyStats(_deadline_ms=cfg.deadline_ms)
        self._client = None
        self._dream = None
        self._frame_ts = None
        self._closed = False

    @property
    def dream_client(self):
        """The underlying DreamClient once open (carries ``last_timing`` for Live View)."""
        return self._client

    @property
    def checkpoint(self) -> str:
        return self.cfg.checkpoint

    @property
    def action_space(self) -> str:
        # The bounce policy consumes normalized 7-DOF joint targets.
        return "joint"

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> "RemoteBouncePolicy":
        if self._closed:
            raise PolicyFatal("policy is closed")
        if not self.cfg.api_key:
            raise PolicyFatal("DREAM_API_KEY is not set")
        _settings.ensure_dream_importable()
        self.cfg.apply_environment()
        try:
            import dream  # noqa: E402

            self._dream = dream
            self._client = dream.DreamClient(api_key=self.cfg.api_key)
        except Exception as exc:  # noqa: BLE001 - normalize into PolicyFatal for switch handling
            self._drop_client()
            raise PolicyFatal(f"dream client init failed: {type(exc).__name__}: {exc}") from exc

        try:
            models = self._client.get_models()
            matched = next((m for m in models if m.id == self.cfg.checkpoint), None)
            if matched is None:
                raise PolicyFatal(
                    f"checkpoint {self.cfg.checkpoint!r} is not in /v1/models: {[m.id for m in models]}"
                )
            if not matched.servable:
                raise PolicyFatal(f"checkpoint {self.cfg.checkpoint!r} is not servable")
            self._client.policy(
                {
                    "checkpoint": self.cfg.checkpoint,
                    "action_hz": self.cfg.action_hz,
                    "execution_horizon": self.cfg.execution_horizon,
                    "timeout_ms": self.cfg.timeout_ms,
                    "strict": self.cfg.strict,
                    "_record": False,
                }
            )
        except PolicyFatal:
            self._drop_client()
            raise
        except Exception as exc:  # noqa: BLE001 - model unavailable / timeout / protocol error
            self._drop_client()
            raise PolicyFatal(
                f"policy open failed for checkpoint {self.cfg.checkpoint!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return self

    def _drop_client(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass

    def reset_episode(self) -> None:
        if self._client is not None:
            self._client.reset_episode()
        self._frame_ts = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None

    def __enter__(self) -> "RemoteBouncePolicy":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- observation mapping -------------------------------------------------

    def obs_to_parts(self, obs: np.ndarray) -> dict[str, list[float]]:
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        if x.shape != (OBS_DIM,):
            raise PolicyFatal(f"observation must have {OBS_DIM} values, got {x.shape[0]}")
        if not np.isfinite(x).all():
            raise PolicyFatal("observation contains non-finite values")
        arm_q = x[0:7] + self.ready
        arm_dq = x[7:14]
        ball_pos = x[14:17] + self.ready_center
        ball_vel = x[17:20]
        last_action = x[20:27]
        return {
            "state.arm_q": arm_q.tolist(),
            "state.arm_dq": arm_dq.tolist(),
            "state.ball_pos": ball_pos.tolist(),
            "state.ball_vel": ball_vel.tolist(),
            "state.last_action": last_action.tolist(),
        }

    # -- inference -----------------------------------------------------------

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._client is None:
            raise PolicyFatal("policy is not open; call open() first")
        observation = self.obs_to_parts(obs)
        ts = time.monotonic()
        if self._frame_ts is not None and ts < self._frame_ts:
            ts = self._frame_ts
        self._frame_ts = ts
        try:
            self._client.set_observation(
                {self.cfg.dummy_frame_key: self.cfg.dummy_frame_b64},
                observation,
                timestamp=ts,
            )
        except self._dream.DreamError as exc:
            self.stats.failures += 1
            self.stats.last_error = f"{type(exc).__name__}: {exc}"
            raise PolicyFatal(f"set_observation failed: {type(exc).__name__}: {exc}") from exc

        t0 = time.perf_counter()
        action = self._get_action_with_retry()
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.record_rtt(rtt_ms)
        return self._parse_action(action)

    def _get_action_with_retry(self) -> dict:
        dream = self._dream
        attempts = max(0, int(self.cfg.retries)) + 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return self._client.get_action()
            except dream.DreamSessionExpired as exc:
                self.stats.session_expired += 1
                self.stats.last_error = f"DreamSessionExpired: {exc}"
                last_exc = exc
                if attempt + 1 < attempts:
                    self.stats.retries += 1
                    continue
            except (dream.DreamTimeout, dream.DreamProtocolError) as exc:
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                last_exc = exc
                if attempt + 1 < attempts:
                    self.stats.retries += 1
                    time.sleep(self.cfg.retry_backoff_s)
                    continue
            except (dream.DreamAuthError, dream.DreamBadRequest, dream.DreamConfigError,
                    dream.DreamObservationError, dream.DreamActionError) as exc:
                # Must precede DreamServerError: DreamAuthError and DreamBadRequest subclass it.
                self.stats.failures += 1
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc
            except dream.DreamServerError as exc:
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                last_exc = exc
                retryable = bool(getattr(exc, "retryable", False))
                if retryable and attempt + 1 < attempts:
                    self.stats.retries += 1
                    wait = getattr(exc, "retry_after_s", None)
                    time.sleep(max(self.cfg.retry_backoff_s, float(wait or 0.0)))
                    continue
                if retryable:
                    break
                self.stats.failures += 1
                raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc
            except dream.DreamError as exc:
                self.stats.failures += 1
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc
        self.stats.failures += 1
        raise PolicyUnavailable(f"get_action failed after {attempts} attempts: {last_exc}") from last_exc

    def _parse_action(self, action: dict) -> np.ndarray:
        per_key = action.get("per_key") if isinstance(action, dict) else None
        if not isinstance(per_key, dict) or ACTION_KEY not in per_key:
            self.stats.failures += 1
            keys = sorted(per_key) if isinstance(per_key, dict) else None
            self.stats.last_error = f"reply has no {ACTION_KEY} (keys={keys})"
            raise PolicyFatal(f"platform reply has no {ACTION_KEY}: keys={keys}")
        rows = np.asarray(per_key[ACTION_KEY], dtype=np.float64)
        if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] != ACTION_DIM:
            self.stats.failures += 1
            self.stats.last_error = f"{ACTION_KEY} has shape {rows.shape}, expected [H, {ACTION_DIM}]"
            raise PolicyFatal(f"{ACTION_KEY} has shape {rows.shape}, expected [H, {ACTION_DIM}]")
        row = rows[0]
        if not np.isfinite(row).all():
            self.stats.failures += 1
            self.stats.last_error = f"{ACTION_KEY} contains non-finite values"
            raise PolicyFatal(f"{ACTION_KEY} contains non-finite values")
        return row.astype(np.float32)


class RemoteActionPolicy:
    """Generic joint policy over DreamAPI ``/v1/get_action`` returning action chunks.

    Unlike ``RemoteBouncePolicy`` (which hard-codes the 27-dim bounce observation and
    returns one row), this adapter returns the full ``[H, D]`` chunk so the control
    loop can play it at ``action_hz``.  Observation names follow the station's generic
    schema parts: ``state.arm_q``, ``state.arm_dq``, ``state.last_action``,
    ``state.ball_pos`` and ``state.ball_vel``.
    """

    def __init__(
        self,
        cfg: _settings.Settings,
        ready: np.ndarray,
        ready_center: np.ndarray,
        *,
        action_key: str = "action.joint",
        parts: list[str] | None = None,
        centered: bool = False,
        action_hz: float | None = None,
    ):
        self.cfg = cfg
        self.ready = np.asarray(ready, dtype=np.float64).reshape(-1)
        self.ready_center = np.asarray(ready_center, dtype=np.float64).reshape(3)
        self.parts = list(parts or ["joint_pos", "joint_vel", "last_action"])
        self.centered = bool(centered)
        self.default_action_key = action_key
        self._action_hz = float(action_hz) if action_hz else 20.0
        self.stats = PolicyStats(_deadline_ms=cfg.deadline_ms)
        self._client = None
        self._dream = None
        self._closed = False

    @property
    def dream_client(self):
        return self._client

    @property
    def checkpoint(self) -> str:
        return self.cfg.checkpoint

    @property
    def action_hz(self) -> float:
        return self._action_hz

    @property
    def action_space(self) -> str:
        return "joint"

    def open(self) -> "RemoteActionPolicy":
        if self._closed:
            raise PolicyFatal("policy is closed")
        if not self.cfg.api_key:
            raise PolicyFatal("DREAM_API_KEY is not set")
        _settings.ensure_dream_importable()
        self.cfg.apply_environment()
        try:
            import dream  # noqa: E402

            self._dream = dream
            self._client = dream.DreamClient(api_key=self.cfg.api_key)
        except Exception as exc:  # noqa: BLE001
            self._drop_client()
            raise PolicyFatal(f"dream client init failed: {type(exc).__name__}: {exc}") from exc
        try:
            models = self._client.get_models()
            matched = next((m for m in models if m.id == self.cfg.checkpoint), None)
            if matched is None:
                raise PolicyFatal(
                    f"checkpoint {self.cfg.checkpoint!r} is not in /v1/models: {[m.id for m in models]}"
                )
            if not matched.servable:
                raise PolicyFatal(f"checkpoint {self.cfg.checkpoint!r} is not servable")
            self._client.policy(
                {
                    "checkpoint": self.cfg.checkpoint,
                    "action_hz": self.cfg.action_hz,
                    "execution_horizon": self.cfg.execution_horizon,
                    "timeout_ms": self.cfg.timeout_ms,
                    "strict": self.cfg.strict,
                    "_record": False,
                }
            )
        except PolicyFatal:
            self._drop_client()
            raise
        except Exception as exc:  # noqa: BLE001
            self._drop_client()
            raise PolicyFatal(
                f"policy open failed for checkpoint {self.cfg.checkpoint!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return self

    def _drop_client(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass

    def reset_episode(self) -> None:
        if self._client is not None:
            self._client.reset_episode()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._drop_client()

    def obs_to_parts(self, obs: np.ndarray) -> dict[str, list[float]]:
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        if not np.isfinite(x).all():
            raise PolicyFatal("observation contains non-finite values")
        n = self.ready.shape[0]
        cursor = 0
        parts: dict[str, list[float]] = {}
        for name in self.parts:
            if name == "joint_pos":
                segment = x[cursor : cursor + n] + (self.ready if self.centered else 0.0)
                cursor += n
                parts["state.arm_q"] = segment.tolist()
            elif name == "joint_vel":
                parts["state.arm_dq"] = x[cursor : cursor + n].tolist()
                cursor += n
            elif name == "last_action":
                parts["state.last_action"] = x[cursor : cursor + n].tolist()
                cursor += n
            elif name == "ball_pos":
                parts["state.ball_pos"] = (x[cursor : cursor + 3] + self.ready_center).tolist()
                cursor += 3
            elif name == "ball_vel":
                parts["state.ball_vel"] = x[cursor : cursor + 3].tolist()
                cursor += 3
            else:
                raise PolicyFatal(f"unsupported observation part {name!r}")
        return parts

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._client is None:
            raise PolicyFatal("policy is not open; call open() first")
        ts = time.monotonic()
        try:
            self._client.set_observation(
                {self.cfg.dummy_frame_key: self.cfg.dummy_frame_b64},
                self.obs_to_parts(obs),
                timestamp=ts,
            )
        except self._dream.DreamError as exc:
            self.stats.failures += 1
            raise PolicyFatal(f"set_observation failed: {type(exc).__name__}: {exc}") from exc
        t0 = time.perf_counter()
        action = self._get_action_with_retry()
        self.stats.record_rtt((time.perf_counter() - t0) * 1000.0)
        per_key = action.get("per_key") if isinstance(action, dict) else None
        if not isinstance(per_key, dict) or not per_key:
            raise PolicyFatal("platform reply has no action rows")
        key = self.default_action_key if self.default_action_key in per_key else next(iter(per_key))
        rows = np.asarray(per_key[key], dtype=np.float64)
        if rows.ndim != 2 or rows.shape[0] < 1 or not np.isfinite(rows).all():
            raise PolicyFatal(f"{key} has invalid shape {rows.shape}")
        return rows.astype(np.float32)

    def _get_action_with_retry(self) -> dict:
        dream = self._dream
        attempts = max(0, int(self.cfg.retries)) + 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return self._client.get_action()
            except dream.DreamSessionExpired as exc:
                self.stats.session_expired += 1
                last_exc = exc
                if attempt + 1 < attempts:
                    self.stats.retries += 1
                    continue
            except (dream.DreamTimeout, dream.DreamProtocolError) as exc:
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                last_exc = exc
                if attempt + 1 < attempts:
                    self.stats.retries += 1
                    time.sleep(self.cfg.retry_backoff_s)
                    continue
            except dream.DreamError as exc:
                self.stats.failures += 1
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc
        self.stats.failures += 1
        raise PolicyUnavailable(f"get_action failed after {attempts} attempts: {last_exc}") from last_exc


__all__ = [
    "ACTION_DIM",
    "ACTION_KEY",
    "OBS_DIM",
    "PolicyError",
    "PolicyFatal",
    "PolicyStats",
    "PolicyUnavailable",
    "RemoteActionPolicy",
    "RemoteBouncePolicy",
]
