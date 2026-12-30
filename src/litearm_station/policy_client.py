"""Generic inference layer over the official ``dreamlabs-client``.

The client knows no task and no robot: it opens a DreamLabs session for a
checkpoint, reads the model's ``embodiment_config`` (``state`` / ``action`` part
spans, ``video`` roles) from ``GET /v1/models``, sends one observation tick as
``state.<part>`` plus ``video.<role>`` frames and receives the action chunk split
by ``action`` parts.  When the model record carries no ``embodiment_config`` the
caller's fallback config (from ``station.yaml``) is used instead.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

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


@dataclass(frozen=True)
class EmbodimentSpec:
    """Validated view of an ``embodiment_config``."""

    config: dict[str, Any]
    state_spans: tuple[tuple[str, int, int], ...]
    action_spans: tuple[tuple[str, int, int], ...]
    state_width: int
    action_width: int
    video_roles: tuple[str, ...]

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
        return cls(
            config=dict(config),
            state_spans=tuple(state_spans),
            action_spans=tuple(action_spans),
            state_width=state_width,
            action_width=action_width,
            video_roles=tuple(roles),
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
        actuation_spec: Sequence[Any] | None = None,
        action_width: int | None = None,
        expected_embodiment: str | None = None,
        camera_manager: Any = None,
        video_max_age_s: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.ready = np.asarray(ready, dtype=np.float64).reshape(-1)
        self._fallback_config = dict(embodiment_config) if isinstance(embodiment_config, Mapping) else None
        self._observation_schema = observation_schema
        self._action_schema = action_schema
        self._action_hz = float(action_hz) if action_hz else float(cfg.action_hz or 50.0)
        self.prompt = str(prompt or "")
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
        self.expected_embodiment = (expected_embodiment or "").strip() or None
        self.camera_manager = camera_manager
        self.video_max_age_s = video_max_age_s
        self.model_record: Any = None
        self.video_missing_roles: list[str] = []
        self.required_capabilities: list[str] = []

    @property
    def dream_client(self):
        return self._client

    @property
    def checkpoint(self) -> str:
        return self.cfg.checkpoint

    @property
    def action_space(self) -> str:
        return "joint"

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
            if spec.action_width != self._expected_action_width:
                raise PolicyFatal(
                    f"embodiment_config action width {spec.action_width} does not match "
                    f"actuator count {self._expected_action_width}"
                )
            policy_config: dict[str, Any] = {
                "checkpoint": self.cfg.checkpoint,
                "embodiment": config,
                "action_hz": self._action_hz,
                "execution_horizon": self.cfg.execution_horizon,
                "timeout_ms": self.cfg.timeout_ms,
                "strict": self.cfg.strict,
                "_record": False,
            }
            self._client.policy(policy_config)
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
        """Use the contract's action_hz / required_capabilities when /v1/models exposes them.

        The official client keeps its Model dataclass minimal, so optional contract fields are
        read from the HTTP /v1/models response (falling back to attributes on the record).
        """
        extras: dict[str, Any] = {}
        for key in ("action_hz", "required_capabilities"):
            if hasattr(model, key):
                extras[key] = getattr(model, key)
        fetched = _fetch_contract_extras(self.cfg, self.cfg.checkpoint)
        for key, value in (fetched or {}).items():
            extras.setdefault(key, value)
        action_hz = extras.get("action_hz")
        if isinstance(action_hz, (int, float)) and not isinstance(action_hz, bool) and action_hz > 0:
            self._action_hz = float(action_hz)
        caps = extras.get("required_capabilities")
        if isinstance(caps, (list, tuple)):
            self.required_capabilities = [str(item) for item in caps if str(item)]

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
        if self.prompt:
            parts["prompt"] = self.prompt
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
        if combined.shape[1] != self._expected_action_width:
            raise PolicyFatal(
                f"action width {combined.shape[1]} does not match expected "
                f"{self._expected_action_width}; refusing to truncate or guess"
            )
        return combined.astype(np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._client is None:
            raise PolicyFatal("policy is not open; call open() first")
        observation = self.obs_to_parts(obs)
        ts = time.monotonic()
        if self._frame_ts is not None and ts < self._frame_ts:
            ts = self._frame_ts
        self._frame_ts = ts
        try:
            self._client.set_observation(self._frames(ts), observation, timestamp=ts)
        except self._dream.DreamError as exc:
            self.stats.failures += 1
            self.stats.last_error = f"{type(exc).__name__}: {exc}"
            raise PolicyFatal(f"set_observation failed: {type(exc).__name__}: {exc}") from exc
        t0 = time.perf_counter()
        reply = self._get_action_with_retry()
        self.stats.record_rtt((time.perf_counter() - t0) * 1000.0)
        return self._parse_action(reply)

    RETRYABLE_SERVER_REASONS = frozenset(
        {"pool_warming", "rate_limited", "queue_timeout", "pool_full"}
    )

    def _get_action_with_retry(self) -> dict:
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
                return self._client.get_action()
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


def _fetch_contract_extras(cfg: _settings.Settings, checkpoint: str) -> dict[str, Any]:
    """Best-effort GET /v1/models for optional action_hz / required_capabilities fields."""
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
                for key in ("action_hz", "required_capabilities")
                if key in item
            }
    return {}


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
]
