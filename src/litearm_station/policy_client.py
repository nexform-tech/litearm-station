"""Generic inference layer over the official ``dreamlabs-client``.

The client knows no task and no robot: it opens a DreamLabs session for a
checkpoint, reads the model's ``embodiment_config`` (``state`` / ``action`` part
spans, ``video`` roles) from ``GET /v1/models``, sends one observation tick as
``state.<part>`` plus ``video.<role>`` frames and receives the action chunk split
by ``action`` parts.  When the model record carries no ``embodiment_config`` the
caller's fallback config (from ``station.yaml``) is used instead.

The session feeds every observation tick into DreamClient's frame ``Window``
(``obs_window`` / ``obs_fps``), reuses DreamClient's ``Pacer`` (``refill_due`` /
``mode``) and ``SeamSmoother`` for async action-chunk prefetching, and never
blocks the control loop with network calls after the first chunk of an episode.
"""

from __future__ import annotations

import collections
import difflib
import inspect
import json
import math
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import settings as _settings
from .station.safety import SafetyError
from .station.tasks import (
    legacy_embodiment_config,
    parse_action_spans,
    parse_state_spans,
    validate_state_spans,
)

# 1x1 white JPEG used as a placeholder frame when a camera role has no live frame.
_PLACEHOLDER_FRAME_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRof"
    "Hh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAHwAA"
    "AQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQR"
    "BRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RF"
    "RkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ip"
    "qrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEB"
    "AAA/APn/2Q=="
)


class PolicyError(Exception):
    """Base error raised by the remote policy."""


class PolicyUnavailable(PolicyError):
    """The policy call did not return an action.

    ``result_unknown`` is True when the request may have executed upstream (timeout,
    protocol error, exhausted session-expired retry): the caller must enter safe stop
    and reset the session instead of reusing the old observation.
    """

    def __init__(self, message: str, *, result_unknown: bool = False) -> None:
        super().__init__(message)
        self.result_unknown = bool(result_unknown)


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
    mode: str = "sync"
    prefetch_hits: int = 0
    prefetch_misses: int = 0
    buffer_rows: int = 0
    install_offset: int = 0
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
            "mode": self.mode,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_misses": self.prefetch_misses,
            "buffer_rows": self.buffer_rows,
            "install_offset": self.install_offset,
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
            "mode": self.mode,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_misses": self.prefetch_misses,
            "buffer_rows": self.buffer_rows,
            "install_offset": self.install_offset,
        }


@dataclass(frozen=True)
class EmbodimentSpec:
    """Validated view of an ``embodiment_config``."""

    config: dict[str, Any]
    state_spans: tuple[tuple[str, int, int], ...]
    action_spans: tuple[tuple[str, int, int], ...]
    state_width: int
    action_width: int
    video_roles: tuple[str, ...]
    parts: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EmbodimentSpec":
        try:
            state_spans = parse_state_spans(config)
            if not state_spans:
                raise PolicyFatal("embodiment_config.state must name at least one part")
            state_width = validate_state_spans(state_spans)
            action_spans = parse_action_spans(config)
            if not action_spans:
                raise PolicyFatal("embodiment_config.action must name at least one part")
            action_width = validate_state_spans(action_spans)
        except SafetyError as exc:
            raise PolicyFatal(f"invalid embodiment_config: {exc}") from exc
        video = config.get("video")
        roles: list[str] = []
        if isinstance(video, Mapping):
            roles = [str(role) for role in video.keys()]
        raw_parts = config.get("parts") if isinstance(config, Mapping) else None
        parts = (
            {str(k): dict(v) for k, v in raw_parts.items() if isinstance(v, Mapping)}
            if isinstance(raw_parts, Mapping)
            else {}
        )
        return cls(
            config=dict(config),
            state_spans=tuple(state_spans),
            action_spans=tuple(action_spans),
            state_width=state_width,
            action_width=action_width,
            video_roles=tuple(roles),
            parts=parts,
        )

    @property
    def required_state_parts(self) -> list[str]:
        return [name for name, _, _ in self.state_spans]


class ContractSession:
    """DreamAPI contract session: ``observation -> action chunk`` via ``dreamlabs-client``.

    Responsibilities are deliberately narrow: resolve the model record and its
    ``embodiment_config``, validate it against the station's actuators/cameras,
    send ``state.<part>`` observations plus ``video.<role>`` frames, and assemble
    the returned ``action.<part>`` chunk of width ``action_width``.  It performs no
    dimension truncation: a width mismatch is a fatal protocol error.
    """

    def __init__(
        self,
        cfg: _settings.Settings,
        ready: np.ndarray,
        *,
        embodiment_config: Mapping[str, Any] | None = None,
        observation_schema: Mapping[str, Any] | None = None,
        action_schema: Mapping[str, Any] | None = None,
        action_hz: float | None = None,
        prompt: str = "",
        prompt_provider: Callable[[], str] | None = None,
        actuation_spec: Sequence[Any] | None = None,
        action_width: int | None = None,
        expected_embodiment: str | None = None,
        camera_manager: Any = None,
        video_max_age_s: float | None = None,
        action_space: str | None = None,
        action_transform: Mapping[str, Any] | None = None,
        eef_cfg: Mapping[str, Any] | None = None,
        eef_mapper: Any = None,
    ) -> None:
        self.cfg = cfg
        self.ready = np.asarray(ready, dtype=np.float64).reshape(-1)
        self._fallback_config = dict(embodiment_config) if isinstance(embodiment_config, Mapping) else None
        self._observation_schema = observation_schema
        self._action_schema = action_schema
        self._action_hz = float(action_hz) if action_hz else float(cfg.action_hz or 50.0)
        self._prompt = str(prompt or "")
        self._prompt_provider = prompt_provider
        self.stats = PolicyStats(_deadline_ms=cfg.deadline_ms)
        self.spec: EmbodimentSpec | None = None
        self._client = None
        self._dream = None
        self._frame_ts: float | None = None
        self._closed = False
        self.actuation_spec = tuple(actuation_spec) if actuation_spec else None
        self._expected_action_width = (
            int(action_width)
            if action_width is not None
            else (len(self.actuation_spec) if self.actuation_spec else len(self.ready))
        )
        self._requested_action_space = str(action_space or "joint")
        self._action_space = self._requested_action_space
        self._raw_action_width = self._expected_action_width
        self._action_transform_cfg = dict(action_transform) if isinstance(action_transform, Mapping) else None
        self._action_transform: Any = None
        self._eef_cfg = dict(eef_cfg or {})
        self.eef_mapper = eef_mapper
        self.expected_embodiment = (expected_embodiment or "").strip() or None
        self.camera_manager = camera_manager
        self.video_max_age_s = video_max_age_s
        self.model_record: Any = None
        self.model_postprocess: dict[str, Any] | None = None
        self.model_horizon: int | None = None
        self.model_normalization: Any = None
        self.trained_inputs: dict[str, Any] | None = None
        self.trained_input_warnings: list[str] = []
        self.video_missing_roles: list[str] = []
        self.required_capabilities: list[str] = []

        # async prefetch / pacing state
        self._cond = threading.Condition()
        self._client_reset_lock = threading.Lock()
        self._tasks: collections.deque[dict[str, Any]] = collections.deque()
        self._worker: threading.Thread | None = None
        self._worker_stop = False
        self._inflight = False
        self._generation = 0
        self._prefetched: tuple[np.ndarray, dict[str, Any]] | None = None
        self._worker_error: Exception | None = None
        self._pending_install_offset = 0
        self._has_delivered = False
        self._last_observed_obs: np.ndarray | None = None
        self._last_obs_parts: dict[str, Any] | None = None
        self._last_frames: dict[str, str] | None = None
        self._last_remaining = 0
        self._last_commanded: np.ndarray | None = None
        self._supports_commanded = False
        self._supports_refill_due = False

    @property
    def dream_client(self):
        return self._client

    @property
    def checkpoint(self) -> str:
        return self.cfg.checkpoint

    @property
    def prompt(self) -> str:
        if self._prompt_provider is not None:
            try:
                return str(self._prompt_provider() or "")
            except Exception:  # noqa: BLE001
                return self._prompt
        return self._prompt

    @prompt.setter
    def prompt(self, value: str) -> None:
        self._prompt = str(value or "")
        self._prompt_provider = None

    def set_task(self, prompt: str) -> None:
        self._prompt = str(prompt or "")
        self._prompt_provider = None
        if self._client is not None and self.spec is not None and self._last_obs_parts is not None:
            parts = dict(self._last_obs_parts)
            if self._prompt:
                parts["prompt"] = self._prompt
            else:
                parts.pop("prompt", None)
            try:
                self._client.set_observation(
                    self._last_frames or self._frames(self._frame_ts),
                    parts,
                    timestamp=self._frame_ts if self._frame_ts is not None else time.monotonic(),
                )
            except Exception:  # noqa: BLE001 - next tick's observe carries the prompt anyway
                pass
        with self._cond:
            had_prefetched = self._prefetched is not None
            if had_prefetched:
                self._prefetched = None
                self.stats.buffer_rows = 0
            inflight = self._inflight
        if (
            self._has_delivered
            and self._async_enabled()
            and not inflight
            and self._worker_error is None
        ):
            self._launch_request(
                commanded=self._last_commanded,
                offset_eligible=self._last_remaining > 0,
            )

    @property
    def action_space(self) -> str:
        return self._action_space

    @property
    def action_width(self) -> int:
        return self._raw_action_width

    @property
    def action_hz(self) -> float:
        return self._action_hz

    @property
    def embodiment_config(self) -> dict[str, Any] | None:
        return self.spec.config if self.spec is not None else self._fallback_config

    @property
    def required_state_parts(self) -> list[str]:
        if self.spec is not None:
            return self.spec.required_state_parts
        if self._fallback_config is not None:
            try:
                return list(EmbodimentSpec.from_config(self._fallback_config).required_state_parts)
            except PolicyFatal:
                return []
        return []

    # -- lifecycle ---------------------------------------------------------

    def _legacy_config(self) -> dict[str, Any]:
        if self._fallback_config is not None:
            return self._fallback_config
        joints = None
        if self.actuation_spec:
            joints = sum(
                1 for a in self.actuation_spec if getattr(a, "kind", "joint") == "joint"
            )
        return legacy_embodiment_config(
            self._observation_schema,
            self._action_schema,
            self._expected_action_width,
            joint_count=joints,
        )

    def _resolve_config(self, model: Any) -> dict[str, Any]:
        found = getattr(model, "embodiment_config", None)
        if isinstance(found, Mapping) and found:
            return dict(found)
        return self._legacy_config()

    def open(self) -> "RemoteEmbodimentPolicy":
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
            self.model_record = matched
            self._check_embodiment(matched)
            self._apply_model_extras(matched)
            config = self._resolve_config(matched)
            spec = EmbodimentSpec.from_config(config)
            self.spec = spec
            space = self._requested_action_space
            if space == "eef":
                if self.eef_mapper is None:
                    raise PolicyFatal("action_space 'eef' requires an EefToJointMap")
                try:
                    from .station.eef import parse_eef_action_parts

                    parse_eef_action_parts(spec.action_spans, rotation=str(self._eef_cfg.get("rotation", "rot6")))
                except Exception as exc:  # noqa: BLE001
                    raise PolicyFatal(f"invalid EEF action contract: {exc}") from exc
                configure = getattr(self.eef_mapper, "configure", None)
                if callable(configure):
                    configure(spec.action_spans)
                self._raw_action_width = spec.action_width
                self._action_space = "eef"
            else:
                if spec.action_width != self._expected_action_width:
                    raise PolicyFatal(
                        f"embodiment_config action width {spec.action_width} does not match "
                        f"actuator count {self._expected_action_width}"
                    )
                self._raw_action_width = spec.action_width
                self._action_space = "joint"
                if self.actuation_spec:
                    try:
                        from .station.action_transform import (
                            ActionTransform,
                            contract_part_metadata,
                        )

                        self._action_transform = ActionTransform(
                            self._action_transform_cfg,
                            action_parts=[(name, end - start) for name, start, end in spec.action_spans],
                            actuation_spec=self.actuation_spec,
                            contract_parts=contract_part_metadata(config),
                            action_hz=self._action_hz,
                            action_space="joint",
                            ready=self.ready,
                        )
                    except Exception as exc:  # noqa: BLE001
                        raise PolicyFatal(f"invalid action transform: {exc}") from exc
            policy_config: dict[str, Any] = {
                "checkpoint": self.cfg.checkpoint,
                "embodiment": config,
                "action_hz": self._action_hz,
                "execution_horizon": self.cfg.execution_horizon,
                "timeout_ms": self.cfg.timeout_ms,
                "strict": self.cfg.strict,
                "obs_window": self.cfg.obs_window,
                "obs_fps": self.cfg.obs_fps,
                "sync_above_ms": self.cfg.sync_above_ms,
                "_record": False,
            }
            self._client.policy(policy_config)
            self._supports_commanded = _accepts_kwarg(self._client.get_action, "commanded")
            self._supports_refill_due = callable(getattr(self._client, "refill_due", None))
            self._start_worker()
            self.trained_inputs = fetch_trained_inputs(self.cfg, self.cfg.checkpoint)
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

    def _apply_model_extras(self, model: Any) -> None:
        """Use the contract's action_hz / required_capabilities when /v1/models exposes them."""
        extras: dict[str, Any] = {}
        for key in ("action_hz", "required_capabilities", "postprocess", "horizon", "normalization"):
            if hasattr(model, key):
                extras[key] = getattr(model, key)
        fetched = fetch_contract_extras(self.cfg, self.cfg.checkpoint)
        for key, value in (fetched or {}).items():
            extras.setdefault(key, value)
        action_hz = extras.get("action_hz")
        if isinstance(action_hz, (int, float)) and not isinstance(action_hz, bool) and action_hz > 0:
            self._action_hz = float(action_hz)
        caps = extras.get("required_capabilities")
        if isinstance(caps, (list, tuple)):
            self.required_capabilities = [str(item) for item in caps if str(item)]
        postprocess = extras.get("postprocess")
        if isinstance(postprocess, Mapping):
            self.model_postprocess = dict(postprocess)
        horizon = extras.get("horizon")
        if isinstance(horizon, int) and not isinstance(horizon, bool) and horizon > 0:
            self.model_horizon = horizon
        self.model_normalization = extras.get("normalization")

    def _check_embodiment(self, model: Any) -> None:
        expected = self.expected_embodiment
        if not expected:
            return
        actual = getattr(model, "embodiment", None)
        if not actual:
            return
        if str(actual) == expected:
            return
        raise PolicyFatal(
            f"model embodiment {actual!r} does not match device embodiment {expected!r}"
        )

    def _drop_client(self) -> None:
        self._stop_worker()
        client = self._client
        self._client = None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker_stop = False
        self._worker = threading.Thread(target=self._worker_loop, name="policy-prefetch", daemon=True)
        self._worker.start()

    def _stop_worker(self) -> None:
        with self._cond:
            self._worker_stop = True
            self._tasks.clear()
            self._cond.notify_all()
        worker = self._worker
        self._worker = None
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)
        with self._cond:
            self._inflight = False

    def invalidate(self) -> None:
        """Discards any buffered/in-flight reply (called on emergency stop)."""
        with self._cond:
            self._generation += 1
            self._tasks.clear()
            self._prefetched = None
            self._worker_error = None
            self._pending_install_offset = 0
            self._has_delivered = False
            self.stats.buffer_rows = 0
            self._cond.notify_all()

    def reset_episode(self) -> None:
        with self._cond:
            self._generation += 1
            self._tasks.clear()
            # Let an in-flight request finish so DreamClient.reset_episode does not race it.
            deadline = time.monotonic() + 1.0
            while self._inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            self._prefetched = None
            self._worker_error = None
            self._pending_install_offset = 0
        self._has_delivered = False
        self._frame_ts = None
        self._last_observed_obs = None
        self._last_obs_parts = None
        self._last_frames = None
        self._last_remaining = 0
        self._last_commanded = None
        if self._action_transform is not None:
            self._action_transform.reset(self.ready)
        mapper_reset = getattr(self.eef_mapper, "reset", None)
        if callable(mapper_reset):
            mapper_reset()
        if self._client is not None:
            try:
                with self._client_reset_lock:
                    self._client.reset_episode()
            except Exception:  # noqa: BLE001 - client may still be busy; next episode wins
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._drop_client()

    def __enter__(self) -> "RemoteEmbodimentPolicy":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- observation / action mapping ---------------------------------------

    def obs_to_parts(self, obs: np.ndarray) -> dict[str, list[float]]:
        if self.spec is None:
            raise PolicyFatal("policy is not open; call open() first")
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        if x.shape != (self.spec.state_width,):
            raise PolicyFatal(
                f"observation must have {self.spec.state_width} values, got {x.shape[0]}"
            )
        if not np.isfinite(x).all():
            raise PolicyFatal("observation contains non-finite values")
        parts: dict[str, list[float]] = {}
        for name, start, end in self.spec.state_spans:
            parts[f"state.{name}"] = x[start:end].tolist()
        if self._action_space == "eef" and self.eef_mapper is not None and hasattr(self.eef_mapper, "state_values"):
            try:
                widths = {name: end - start for name, start, end in self.spec.state_spans}
                q = None
                for key in ("arm_q", "joint_pos"):
                    if key in widths:
                        start = next(s for n, s, e in self.spec.state_spans if n == key)
                        q = x[start:start + widths[key]]
                        break
                if q is None:
                    q = self.ready[: len(getattr(self.eef_mapper, "joint_indices", ()))]
                injected = self.eef_mapper.state_values(q)
                for name, value in injected.items():
                    key = f"state.{name}"
                    if key not in parts:
                        parts[key] = np.asarray(value, dtype=np.float64).reshape(-1).tolist()
            except Exception:  # noqa: BLE001 - best-effort observation supplement
                pass
        prompt = self.prompt
        if prompt:
            parts["prompt"] = prompt
        return parts

    def _frames(self, now: float | None = None) -> dict[str, str]:
        spec = self.spec
        placeholder = _PLACEHOLDER_FRAME_B64
        if spec is None or not spec.video_roles:
            self.video_missing_roles = []
            return {self.cfg.dummy_frame_key: self.cfg.dummy_frame_b64 or placeholder}
        frames: dict[str, str] = {}
        missing: list[str] = []
        if self.camera_manager is not None:
            max_age = self.video_max_age_s
            if max_age is None:
                max_age = getattr(self.camera_manager, "video_max_age_s", None)
            cam_now = (
                self.camera_manager.clock()
                if hasattr(self.camera_manager, "clock") and callable(self.camera_manager.clock)
                else now
            )
            for role in spec.video_roles:
                if max_age is not None and hasattr(self.camera_manager, "get_frame_b64"):
                    b64, _reason = self.camera_manager.get_frame_b64(
                        role, now=cam_now, max_age_s=max_age
                    )
                else:
                    b64, _reason = self.camera_manager.get_frame_b64(role, now=cam_now)
                if b64 is None:
                    missing.append(role)
                else:
                    frames[f"video.{role}"] = b64
        else:
            missing = [str(role) for role in spec.video_roles]
        for role in missing:
            frames[f"video.{role}"] = placeholder
        self.video_missing_roles = missing
        return frames

    def _parse_action(self, reply: dict[str, Any]) -> np.ndarray:
        spec = self.spec
        if spec is None:
            raise PolicyFatal("policy is not open; call open() first")
        per_key = reply.get("per_key") if isinstance(reply, Mapping) else None
        if not isinstance(per_key, Mapping):
            per_key = {}
        columns: list[np.ndarray] = []
        rows_count: int | None = None
        for name, _, _ in spec.action_spans:
            value = per_key.get(f"action.{name}")
            if value is None:
                value = reply.get(f"action.{name}") if isinstance(reply, Mapping) else None
            if value is None:
                raise PolicyFatal(f"platform reply has no action part action.{name}")
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2 or arr.shape[0] < 1 or not np.isfinite(arr).all():
                raise PolicyFatal(f"action.{name} has invalid shape {arr.shape}")
            if rows_count is None:
                rows_count = arr.shape[0]
            elif arr.shape[0] != rows_count:
                raise PolicyFatal(
                    f"action parts disagree on horizon: action.{name} has {arr.shape[0]} rows, "
                    f"expected {rows_count}"
                )
            columns.append(arr)
        combined = np.concatenate(columns, axis=1)
        if combined.shape[1] != self._raw_action_width:
            raise PolicyFatal(
                f"action width {combined.shape[1]} does not match expected "
                f"{self._raw_action_width}; refusing to truncate or guess"
            )
        return combined.astype(np.float32)

    def _process_reply(self, reply: dict[str, Any], commanded: np.ndarray | None) -> np.ndarray:
        rows = self._parse_action(reply)
        if self._action_space == "joint" and self._action_transform is not None:
            try:
                processed = self._action_transform.transform_chunk(rows, prev_target=commanded)
            except Exception as exc:  # noqa: BLE001
                raise PolicyFatal(f"action transform failed: {exc}") from exc
            if processed.ndim == 1:
                processed = processed.reshape(1, -1)
            return processed.astype(np.float32)
        return rows

    # -- observation ticks / async prefetch ---------------------------------

    def observe(
        self,
        obs: np.ndarray,
        *,
        timestamp: float | None = None,
        executed: int = 0,
        remaining: int = 0,
        commanded: Any = None,
    ) -> None:
        if self._closed:
            raise PolicyFatal("policy is closed")
        if self._client is None:
            raise PolicyFatal("policy is not open; call open() first")
        observation = self.obs_to_parts(obs)
        ts = time.monotonic() if timestamp is None else float(timestamp)
        if self._frame_ts is not None and ts < self._frame_ts:
            ts = self._frame_ts
        self._frame_ts = ts
        frames = self._frames(ts)
        try:
            self._client.set_observation(frames, observation, timestamp=ts)
        except self._dream.DreamError as exc:
            self.stats.failures += 1
            self.stats.last_error = f"{type(exc).__name__}: {exc}"
            raise PolicyFatal(f"set_observation failed: {type(exc).__name__}: {exc}") from exc
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        if self.spec is not None and x.shape == (self.spec.state_width,):
            self._last_observed_obs = x.copy()
        self._last_obs_parts = observation
        self._last_frames = frames
        self._last_remaining = int(remaining)
        if commanded is not None:
            arr = np.asarray(commanded, dtype=np.float64).reshape(-1)
            if arr.shape == (self._expected_action_width,) and np.isfinite(arr).all():
                self._last_commanded = arr.copy()
        self.stats.mode = self._effective_mode()
        self._maybe_prefetch(int(executed), int(remaining))

    def _effective_mode(self) -> str:
        setting = str(getattr(self.cfg, "async_prefetch", "auto") or "auto")
        if setting == "off":
            return "sync"
        if setting == "on":
            return "async"
        try:
            raw = getattr(self._client, "mode", None)
            mode = raw() if callable(raw) else raw
            if isinstance(mode, str) and mode in ("async", "sync"):
                return mode
        except Exception:  # noqa: BLE001
            pass
        return "async"

    def _async_enabled(self) -> bool:
        return self._effective_mode() == "async"

    def _refill_due(self, executed: int, remaining: int) -> bool:
        if self._supports_refill_due:
            try:
                return bool(self._client.refill_due(executed, remaining))
            except Exception:  # noqa: BLE001
                pass
        if remaining <= 0:
            return True
        return False

    def _launch_request(self, *, commanded: np.ndarray | None, offset_eligible: bool) -> None:
        with self._cond:
            if self._closed or self._inflight or self._worker_stop:
                return
            self._inflight = True
            self._tasks.append(
                {
                    "generation": self._generation,
                    "commanded": None if commanded is None else commanded.copy(),
                    "offset_eligible": bool(offset_eligible),
                }
            )
            self._cond.notify_all()

    def _maybe_prefetch(self, executed: int, remaining: int) -> None:
        if not self._has_delivered or not self._async_enabled():
            return
        with self._cond:
            if self._inflight or self._prefetched is not None or self._worker_error is not None:
                return
        if not self._refill_due(executed, remaining):
            return
        self._launch_request(
            commanded=self._last_commanded,
            offset_eligible=remaining > 0,
        )

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._tasks and not self._worker_stop:
                    self._cond.wait(timeout=0.5)
                if self._worker_stop and not self._tasks:
                    return
                task = self._tasks.popleft()
            self._execute_task(task)

    def _execute_task(self, task: dict[str, Any]) -> None:
        generation = int(task.get("generation", 0))
        commanded = task.get("commanded")
        offset_eligible = bool(task.get("offset_eligible", False))
        t0 = time.perf_counter()
        error: Exception | None = None
        rows: np.ndarray | None = None
        rtt_s = 0.0
        try:
            reply = self._get_action_with_retry(commanded=commanded)
            rtt_s = time.perf_counter() - t0
            self.stats.record_rtt(rtt_s * 1000.0)
            rows = self._process_reply(reply, commanded)
        except Exception as exc:  # noqa: BLE001 - classified in _get_action_with_retry
            error = exc
            if isinstance(exc, (PolicyUnavailable, PolicyFatal)):
                t = time.perf_counter() - t0
                if not isinstance(exc, PolicyFatal):
                    pass
        stale = False
        with self._cond:
            self._inflight = False
            if generation == self._generation and not self._closed:
                if error is None and rows is not None:
                    offset = 0
                    if offset_eligible and rows.ndim == 2 and rows.shape[0] > 1:
                        offset = int(math.ceil(rtt_s * self._action_hz - 1e-9))
                        offset = max(0, min(offset, rows.shape[0] - 1))
                    self._prefetched = (
                        rows,
                        {"rtt_s": rtt_s, "offset_eligible": offset_eligible, "offset": offset},
                    )
                    self.stats.buffer_rows = int(rows.shape[0]) if rows.ndim == 2 else 1
                elif error is not None:
                    self._worker_error = error
            else:
                stale = True
            self._cond.notify_all()
        if stale and self._client is not None:
            # Reply arrived after estop/reset: discard it and reset the server episode.
            try:
                with self._client_reset_lock:
                    self._client.reset_episode()
            except Exception:  # noqa: BLE001
                pass

    def _take_prefetched(self) -> np.ndarray | None:
        with self._cond:
            item = self._prefetched
            self._prefetched = None
            self._worker_error = None
        if item is None:
            return None
        rows, meta = item
        offset = int(meta.get("offset", 0))
        self._pending_install_offset = offset
        self.stats.install_offset = offset
        self.stats.buffer_rows = 0
        self.stats.prefetch_hits += 1
        return rows

    def _commanded_mapping(self, row: np.ndarray | None) -> dict[str, Any] | None:
        if row is None or self.spec is None:
            return None
        arr = np.asarray(row, dtype=np.float64).reshape(-1)
        if not np.isfinite(arr).all():
            return None
        widths = {name: end - start for name, start, end in self.spec.state_spans}
        joints = np.asarray(
            [
                arr[i]
                for i, spec in enumerate(self.actuation_spec or ())
                if getattr(spec, "kind", "joint") == "joint"
            ],
            dtype=np.float64,
        ) if self.actuation_spec else arr
        out: dict[str, Any] = {}
        if "right_arm" in widths and joints.size >= widths["right_arm"]:
            out["q_r_chunk"] = joints[: widths["right_arm"]]
        if "left_arm" in widths and joints.size >= widths["left_arm"]:
            out["q_l_chunk"] = joints[: widths["left_arm"]]
        if "arm_r.joint_pos" in widths and joints.size >= widths["arm_r.joint_pos"]:
            out["q_r_chunk"] = joints[: widths["arm_r.joint_pos"]]
        if "arm_l.joint_pos" in widths and joints.size >= widths["arm_l.joint_pos"]:
            out["q_l_chunk"] = joints[: widths["arm_l.joint_pos"]]
        if not out and joints.size:
            out["q_r_chunk"] = joints
        return out or None

    def consume_install_offset(self) -> int:
        value = int(self._pending_install_offset)
        self._pending_install_offset = 0
        return value

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._closed:
            raise PolicyFatal("policy is closed")
        if self._client is None:
            raise PolicyFatal("policy is not open; call open() first")
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        already = (
            self._last_observed_obs is not None
            and self._last_observed_obs.shape == x.shape
            and np.array_equal(self._last_observed_obs, x)
        )
        if not already:
            self.observe(obs)
        if not self._has_delivered:
            # Cold start / recovery: use the existing synchronous path for the first chunk.
            t0 = time.perf_counter()
            try:
                reply = self._get_action_with_retry(commanded=self._last_commanded)
            except Exception:
                raise
            rtt_s = time.perf_counter() - t0
            self.stats.record_rtt(rtt_s * 1000.0)
            rows = self._process_reply(reply, self._last_commanded)
            self._has_delivered = True
            self.stats.mode = self._effective_mode()
            return rows
        if self._worker_error is not None:
            with self._cond:
                error = self._worker_error
                if not (isinstance(error, PolicyUnavailable) and getattr(error, "result_unknown", False)):
                    self._worker_error = None
            if error is not None:
                raise error
        rows = self._take_prefetched()
        if rows is not None:
            self.stats.mode = self._effective_mode()
            return rows
        remaining = self._last_remaining
        if self._async_enabled():
            with self._cond:
                inflight = self._inflight
            if not inflight:
                self._launch_request(
                    commanded=self._last_commanded,
                    offset_eligible=remaining > 0,
                )
            self.stats.prefetch_misses += 1
            self.stats.mode = self._effective_mode()
            raise PolicyUnavailable("policy chunk prefetch not ready", result_unknown=False)
        # Sync pacing: wait until the chunk has fully played before asking for the next one.
        if remaining > 0:
            self.stats.prefetch_misses += 1
            self.stats.mode = "sync"
            raise PolicyUnavailable("policy chunk still playing (sync)", result_unknown=False)
        with self._cond:
            inflight = self._inflight
        if not inflight:
            self._launch_request(commanded=self._last_commanded, offset_eligible=False)
        self.stats.prefetch_misses += 1
        self.stats.mode = "sync"
        raise PolicyUnavailable("policy chunk request in flight (sync)", result_unknown=False)

    RETRYABLE_SERVER_REASONS = frozenset(
        {"pool_warming", "rate_limited", "queue_timeout", "pool_full"}
    )

    def _call_get_action(self, commanded: np.ndarray | None) -> dict:
        payload = self._commanded_mapping(commanded)
        if payload is not None and self._supports_commanded:
            return self._client.get_action(commanded=payload)
        return self._client.get_action()

    def _get_action_with_retry(self, commanded: np.ndarray | None = None) -> dict:
        """Call get_action with safe retry classification (Phase 1).

        * DreamTimeout / DreamProtocolError: the request may have executed upstream
          (state advanced and/or billed), so never retry -> result_unknown.
        * DreamSessionExpired: the official contract allows one resend on the new session.
        * DreamServerError: only explicit retryable refusals that guarantee the request was
          not executed (pool_warming/rate_limited/queue_timeout/pool_full) are retried.
        * Auth/bad-request/action errors and unknown errors are fatal.
        """
        dream = self._dream
        retries_allowed = max(0, int(self.cfg.retries))
        retryable_used = 0
        session_retries = 0

        def _types(*names: str) -> tuple[type[BaseException], ...]:
            return tuple(
                cls
                for cls in (getattr(dream, name, None) for name in names)
                if isinstance(cls, type) and issubclass(cls, BaseException)
            )

        timeout_types = _types("DreamTimeout")
        protocol_types = _types("DreamProtocolError", "DreamTransportError")
        session_expired_types = _types("DreamSessionExpired")
        server_types = _types("DreamServerError")
        fatal_server_types = _types("DreamAuthError", "DreamBadRequest", "DreamActionError")

        while True:
            try:
                return self._call_get_action(commanded)
            except Exception as exc:  # noqa: BLE001 - classified below against dream types
                if session_expired_types and isinstance(exc, session_expired_types):
                    self.stats.session_expired += 1
                    self.stats.last_error = f"{type(exc).__name__}: {exc}"
                    if session_retries < 1:
                        session_retries += 1
                        self.stats.retries += 1
                        continue
                    self.stats.failures += 1
                    raise PolicyUnavailable(
                        f"get_action failed after session expiry retry (result unknown): {exc}",
                        result_unknown=True,
                    ) from exc
                if timeout_types and isinstance(exc, timeout_types):
                    self.stats.failures += 1
                    self.stats.last_error = f"{type(exc).__name__}: {exc}"
                    raise PolicyUnavailable(
                        f"get_action timed out (result unknown): {type(exc).__name__}: {exc}",
                        result_unknown=True,
                    ) from exc
                if protocol_types and isinstance(exc, protocol_types):
                    self.stats.failures += 1
                    self.stats.last_error = f"{type(exc).__name__}: {exc}"
                    raise PolicyUnavailable(
                        f"get_action protocol error (result unknown): {type(exc).__name__}: {exc}",
                        result_unknown=True,
                    ) from exc
                if fatal_server_types and isinstance(exc, fatal_server_types):
                    self.stats.failures += 1
                    self.stats.last_error = f"{type(exc).__name__}: {exc}"
                    raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc
                if server_types and isinstance(exc, server_types):
                    reason = str(getattr(exc, "reason", "") or "")
                    retryable = bool(getattr(exc, "retryable", False))
                    if (
                        retryable
                        and reason in self.RETRYABLE_SERVER_REASONS
                        and retryable_used < retries_allowed
                    ):
                        retryable_used += 1
                        self.stats.retries += 1
                        retry_after = getattr(exc, "retry_after_s", None)
                        delay = (
                            float(retry_after)
                            if isinstance(retry_after, (int, float)) and retry_after > 0
                            else float(self.cfg.retry_backoff_s)
                        )
                        time.sleep(min(delay, 5.0))
                        continue
                    self.stats.failures += 1
                    self.stats.last_error = f"{type(exc).__name__}: {exc}"
                    if retryable and reason in self.RETRYABLE_SERVER_REASONS:
                        raise PolicyUnavailable(
                            f"get_action refused without execution after retries: {exc}",
                            result_unknown=False,
                        ) from exc
                    raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc
                if isinstance(exc, getattr(dream, "DreamError", ())):
                    self.stats.failures += 1
                    self.stats.last_error = f"{type(exc).__name__}: {exc}"
                    raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc
                self.stats.failures += 1
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                raise PolicyFatal(f"{type(exc).__name__}: {exc}") from exc


def _accepts_kwarg(func: Any, name: str) -> bool:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


def fetch_contract_extras(cfg: _settings.Settings, checkpoint: str) -> dict[str, Any]:
    """Best-effort GET /v1/models for optional contract fields."""
    base = (cfg.gateway_url or cfg.platform_url or "").rstrip("/")
    if not base or not cfg.api_key:
        return {}
    try:
        request = urllib.request.Request(
            base + "/v1/models",
            headers={
                "Authorization": f"Bearer {cfg.api_key}",
                "Accept": "application/json",
            },
            method="GET",
        )
        with urllib.request.urlopen(request, timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - optional contract extras must never block open()
        return {}
    if not isinstance(payload, list):
        return {}
    for item in payload:
        if isinstance(item, dict) and item.get("id") == checkpoint:
            return {
                key: item[key]
                for key in (
                    "action_hz",
                    "required_capabilities",
                    "postprocess",
                    "horizon",
                    "normalization",
                )
                if key in item
            }
    return {}


# Backward-compatible private name used by older callers/tests.
_fetch_contract_extras = fetch_contract_extras


def fetch_trained_inputs(cfg: _settings.Settings, checkpoint: str) -> dict[str, Any] | None:
    """Best-effort ``dream.trained_inputs.fetch``; silently skipped when unavailable."""
    if not checkpoint:
        return None
    try:
        _settings.ensure_dream_importable()
        cfg.apply_environment()
        try:
            from dream import trained_inputs  # type: ignore
        except Exception:  # noqa: BLE001
            return None
        fetch = getattr(trained_inputs, "fetch", None)
        if not callable(fetch):
            return None
        result = fetch(checkpoint, cfg.api_key)
        return result if isinstance(result, Mapping) else None
    except Exception:  # noqa: BLE001
        return None


def trained_input_warnings(
    trained: Mapping[str, Any] | None,
    checkpoint: str,
    *,
    camera_sizes: Mapping[str, Sequence[Sequence[int]]] | None = None,
    prompt: str | None = None,
) -> list[str]:
    """Warns on camera aspect / prompt drift from a fine-tune's training data (never refuses)."""
    if not isinstance(trained, Mapping):
        return []
    warnings: list[str] = []
    tolerance = 0.05
    cameras = trained.get("cameras") if isinstance(trained.get("cameras"), Mapping) else {}
    for role, sizes in cameras.items():
        current = (camera_sizes or {}).get(str(role))
        if not current or not sizes:
            continue
        try:
            w, h = (float(v) for v in current)
            ratio = w / h if h else 0.0
            trained_sizes = [(float(pair[0]), float(pair[1])) for pair in sizes if len(pair) >= 2]
            if not trained_sizes:
                continue
            if all(abs(ratio / (tw / th) - 1.0) > tolerance for tw, th in trained_sizes if th):
                shown = " or ".join(f"{int(tw)} x {int(th)}" for tw, th in trained_sizes)
                warnings.append(
                    f"camera {role!r} is {int(w)} x {int(h)} (aspect {ratio:.2f}) but {checkpoint} was "
                    f"trained on {shown}; send it at its training aspect"
                )
        except Exception:  # noqa: BLE001
            continue
    prompts = trained.get("prompts") if isinstance(trained.get("prompts"), (list, tuple)) else []
    if isinstance(prompt, str) and prompt and prompts:
        plain_tasks = {_plain_prompt(str(t)): str(t) for t in prompts}

        def plain(text: str) -> str:
            return _plain_prompt(text)

        if plain(prompt) not in plain_tasks:
            close = difflib.get_close_matches(plain(prompt), list(plain_tasks), n=1, cutoff=0.6)
            hint = f"closest is {plain_tasks[close[0]]!r}" if close else f"{len(prompts)} training task(s)"
            warnings.append(
                f"prompt {prompt!r} is none of the tasks {checkpoint} was trained on ({hint})"
            )
    return warnings


def _plain_prompt(text: str) -> str:
    import re

    return re.sub(r"\s+", " ", text).strip().strip(".!?,;:").strip().casefold()


# Backward-compatible name used by older callers/tests.
RemoteEmbodimentPolicy = ContractSession

__all__ = [
    "ContractSession",
    "EmbodimentSpec",
    "PolicyError",
    "PolicyFatal",
    "PolicyStats",
    "PolicyUnavailable",
    "RemoteEmbodimentPolicy",
    "fetch_contract_extras",
    "fetch_trained_inputs",
    "trained_input_warnings",
]
