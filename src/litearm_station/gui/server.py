"""FastAPI app: static UI hosting, REST API, MJPEG camera streams and ``/ws``.

Transport only: every state transition and command goes through
``StationService``.  The server always binds loopback; ``/ws`` additionally
rejects non-loopback Host headers and cross-origin browser handshakes.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__
from ..assistant.service import (
    AssistantError,
    AssistantService,
    AssistantUnavailable,
    ConversationBusy,
    ConversationNotFound,
    InvalidRequest,
    create_assistant_service,
)
from ..config import VALID_POLICY_BACKENDS, VALID_SAFE_STOP, ConfigError
from ..platform_client import PlatformApiError, PlatformUnavailable
from ..station.errors import RunnerError
from .service import CONTROL_ACTIONS, StationService

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_HTTP_PORT = 8765
HTTP_PORT_TRIES = 50
DEFAULT_STATE_HZ = 20.0
DEFAULT_CAMERA_FPS = 10.0


def _env_dev_origins() -> frozenset[str]:
    raw = os.environ.get("LITEARM_DEV_ORIGINS", "").strip()
    origins = {"http://localhost:5173", "http://127.0.0.1:5173"}
    if raw:
        origins.update(item.strip().rstrip("/") for item in raw.split(",") if item.strip())
    return frozenset(origins)


DEV_ORIGINS = _env_dev_origins()


def _hostname_of(netloc: str) -> str:
    text = (netloc or "").strip().lower()
    if text.startswith("["):
        return text[1:].split("]", 1)[0]
    return text.rsplit(":", 1)[0] if ":" in text else text


def is_loopback_host(host: str) -> bool:
    return _hostname_of(host) in LOOPBACK_HOSTS


def origin_allowed(origin: str, host: str, extra: Iterable[str] = ()) -> bool:
    """Same-origin browser WS handshake + loopback Host (blocks DNS rebinding).

    No ``Origin`` header means a non-browser local client (allowed).
    """
    if not is_loopback_host(host):
        return False
    if not origin:
        return True
    if origin in DEV_ORIGINS or origin in extra:
        return True
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return False
    return parts.netloc.lower() == host.strip().lower()


def pick_free_http_port(host: str = "127.0.0.1", start: int = DEFAULT_HTTP_PORT, tries: int = HTTP_PORT_TRIES) -> int:
    for port in range(int(start), int(start) + int(tries)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise OSError(f"{host}:{start}..{start + tries - 1} are all in use")


def _bundled_ui_dir() -> Optional[Path]:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        for candidate in (Path(base) / "ui" / "dist", Path(base) / "dist"):
            if (candidate / "index.html").is_file():
                return candidate
    try:
        from importlib.resources import files

        resource = files("litearm_station").joinpath("ui_dist.zip")
        if resource.is_file():
            return _extract_bundled_ui(resource.read_bytes())
    except Exception:  # noqa: BLE001 - package data may be absent in a source checkout
        pass
    return None


def _extract_bundled_ui(data: bytes) -> Optional[Path]:
    """Extracts the wheel-bundled UI archive into a per-version cache directory."""
    import hashlib
    import io
    import tempfile
    import zipfile

    digest = hashlib.sha256(data).hexdigest()[:12]
    target = Path.home() / ".litearm" / "ui" / digest
    if (target / "index.html").is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"unsafe UI archive member: {name!r}")
        tmp = Path(tempfile.mkdtemp(prefix="ui-", dir=str(target.parent)))
        try:
            archive.extractall(tmp)
            try:
                tmp.replace(target)
            except OSError:
                if not (target / "index.html").is_file():
                    raise
        finally:
            if tmp.exists():
                import shutil

                shutil.rmtree(tmp, ignore_errors=True)
    return target if (target / "index.html").is_file() else None


def resolve_ui_dir(ui_dir: str | Path | None = None, *, repo_dist: Path | None = None) -> Optional[Path]:
    """Resolve the built frontend directory; returns None if not built."""
    explicit = ui_dir or os.environ.get("LITEARM_UI_DIR", "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        return path if (path / "index.html").is_file() else None
    bundled = _bundled_ui_dir()
    if bundled is not None:
        return bundled
    base = repo_dist if repo_dist is not None else Path(__file__).resolve().parents[3] / "ui" / "dist"
    return base if (base / "index.html").is_file() else None


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _dumps(payload: Any) -> str:
    return json.dumps(_jsonable(payload), ensure_ascii=False, allow_nan=False, default=str)


def _raise_http(exc: Exception) -> None:
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, PlatformApiError):
        status = exc.status_code if 400 <= exc.status_code < 500 else 502
        raise HTTPException(status_code=status, detail=f"{exc.code}: {exc.message}") from exc
    if isinstance(exc, PlatformUnavailable):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if isinstance(exc, (ConfigError, ValueError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, RunnerError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail=str(exc)) from exc


class ControlBody(BaseModel):
    action: str


class BindBody(BaseModel):
    device_id: str


class LoginBody(BaseModel):
    api_key: str
    api_url: str = ""
    gateway_url: str = ""
    data_url: str = ""


class RegisterBody(BaseModel):
    serial: str = ""
    name: str = ""
    model: str = ""
    driver_mode: str | None = None
    port: str = ""
    embodiment: str = ""
    checkpoint: str = ""
    cameras: Any = None
    dry_run: bool = False
    dry_run_s: float = 0.5
    save: bool = True
    register_device: bool = True


class AssistantChatBody(BaseModel):
    conversation_id: str
    message: str


class AssistantConfirmBody(BaseModel):
    conversation_id: str
    call_id: str
    approved: bool = False


class PostprocessCalibrateBody(BaseModel):
    duration_s: float = 3.0
    apply: bool = False
    dry_preview: bool = False
    checkpoint: str | None = None


class ExportBody(BaseModel):
    format: str = "jsonl"
    source: str | None = None
    name: str | None = None
    content: str | None = None
    limit: int = 10000
    level: str | None = None
    category: str | None = None
    q: str | None = None


class _SpaStaticFiles(StaticFiles):
    """Serve ``index.html`` for client-side routes, 404 for unknown assets/API."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            clean = path.strip("/")
            if exc.status_code == 404 and not clean.startswith("api") and "." not in clean.rsplit("/", 1)[-1]:
                return await super().get_response("index.html", scope)
            raise


def _raise_assistant_http(exc: AssistantError) -> None:
    if isinstance(exc, ConversationNotFound):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ConversationBusy):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, InvalidRequest):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, AssistantUnavailable):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail=str(exc)) from exc


def create_app(
    service: StationService,
    *,
    ui_dir: str | Path | None = None,
    version: str = __version__,
    allow_origins: Iterable[str] = (),
    state_hz: float = DEFAULT_STATE_HZ,
    camera_fps: float = DEFAULT_CAMERA_FPS,
    assistant: AssistantService | None = None,
) -> FastAPI:
    resolved_ui = resolve_ui_dir(ui_dir)
    extra_origins = tuple(allow_origins)
    explicit_assistant = assistant
    assistant_service = assistant if assistant is not None else create_assistant_service(service)
    app = FastAPI(title="litearm-station-daemon", version=version, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = service
    app.state.assistant = assistant_service

    def _assistant_signature() -> tuple[Any, ...]:
        cfg = getattr(service, "cfg", None)
        creds = getattr(service, "creds", None)
        acfg = getattr(cfg, "assistant", None) if cfg is not None else None
        return (
            getattr(acfg, "enabled", None),
            getattr(acfg, "base_url", None),
            getattr(acfg, "model", None),
            getattr(acfg, "gateway_path", None),
            getattr(acfg, "credential", None),
            getattr(acfg, "allow_direct", None),
            getattr(creds, "api_key", None),
            getattr(creds, "assistant_api_key", None),
            getattr(creds, "api_url", None),
            getattr(creds, "gateway_url", None),
            getattr(creds, "resolved_gateway_url", lambda *_: "")(cfg) if creds is not None else "",
            os.environ.get("LITEARM_API_KEY", ""),
            os.environ.get("LITEARM_ASSISTANT_URL", ""),
            os.environ.get("LITEARM_ASSISTANT_API_KEY", ""),
        )

    assistant_state: dict[str, Any] = {
        "service": assistant_service,
        "signature": None if explicit_assistant is not None else _assistant_signature(),
    }

    def current_assistant() -> AssistantService:
        """Rebuild the assistant when credentials/config changed (login, bind, setup)."""
        if explicit_assistant is not None:
            return explicit_assistant
        signature = _assistant_signature()
        if signature != assistant_state["signature"]:
            old = assistant_state["service"]
            new = create_assistant_service(service)
            assistant_state["service"] = new
            assistant_state["signature"] = signature
            app.state.assistant = new
            import asyncio as _asyncio

            try:
                _asyncio.get_running_loop().create_task(old.aclose())
            except RuntimeError:
                pass
        return assistant_state["service"]
    app.state.ui_dir = resolved_ui

    @app.middleware("http")
    async def _loopback_only(request: Request, call_next):
        if not is_loopback_host(request.headers.get("host", "")):
            return JSONResponse({"detail": "loopback Host required"}, status_code=403)
        return await call_next(request)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        link = service.link
        return {
            "ok": True,
            "ui": resolved_ui is not None,
            "connected": bool(link.connected) if link is not None else False,
            "state": service.state_value,
            "version": version,
        }

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "version": version,
            "policy_backends": list(VALID_POLICY_BACKENDS),
            "safe_stop_modes": list(VALID_SAFE_STOP),
            "control_actions": list(CONTROL_ACTIONS),
        }

    @app.get("/api/status")
    def status() -> JSONResponse:
        return JSONResponse(_jsonable(service.snapshot()))

    @app.get("/api/models")
    def models(all: bool = False, refresh: bool = False) -> dict[str, Any]:
        try:
            return _jsonable(service.list_models(include_all=all, refresh=refresh))
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.get("/api/policy/postprocess")
    def policy_postprocess_get() -> dict[str, Any]:
        try:
            return _jsonable(service.postprocess_info())
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.post("/api/policy/postprocess")
    def policy_postprocess_update(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return _jsonable(service.update_postprocess(payload))
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.post("/api/policy/postprocess/calibrate")
    async def policy_postprocess_calibrate(body: PostprocessCalibrateBody) -> dict[str, Any]:
        try:
            return _jsonable(
                await run_in_threadpool(
                    service.calibrate_postprocess,
                    body.duration_s,
                    apply=body.apply and not body.dry_preview,
                    dry_preview=body.dry_preview,
                    checkpoint=body.checkpoint,
                )
            )
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.delete("/api/policy/postprocess/calibration")
    def policy_postprocess_delete_calibration() -> dict[str, Any]:
        try:
            return _jsonable(service.delete_postprocess_calibration())
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.get("/api/devices")
    def devices(limit: int = 100) -> dict[str, Any]:
        try:
            return {"devices": service.list_devices(limit=limit)}
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.get("/api/devices/current")
    def device_current() -> dict[str, Any]:
        return _jsonable(service.current_device_status())

    @app.post("/api/devices/bind")
    def device_bind(body: BindBody) -> dict[str, Any]:
        """Select an existing platform device locally; never registers/binds on the platform."""
        try:
            return _jsonable(service.bind_device(body.device_id))
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.get("/api/auth/status")
    def auth_status() -> dict[str, Any]:
        try:
            return service.auth_status()
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.post("/api/auth/login")
    def auth_login(body: LoginBody) -> dict[str, Any]:
        try:
            return service.auth_login(
                api_key=body.api_key,
                api_url=body.api_url,
                gateway_url=body.gateway_url,
                data_url=body.data_url,
            )
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.get("/api/discovery")
    def discovery() -> dict[str, list[str]]:
        return service.discovery()

    @app.post("/api/setup/dry-run")
    def setup_dry_run(body: RegisterBody) -> dict[str, Any]:
        try:
            return service.dry_run_test(body.model_dump())
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.post("/api/setup/register")
    def setup_register(body: RegisterBody) -> dict[str, Any]:
        try:
            return service.register_setup(body.model_dump())
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.post("/api/control")
    async def control(body: ControlBody) -> dict[str, Any]:
        try:
            return await run_in_threadpool(service.command, body.action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"code": "invalid_command", "message": str(exc)}) from exc

    @app.get("/api/config")
    def config_get() -> JSONResponse:
        return JSONResponse(_jsonable(service.config_get()))

    @app.post("/api/config")
    @app.put("/api/config")
    def config_update(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        data = payload.get("config", payload) if isinstance(payload, dict) else payload
        try:
            result = service.config_update(data)
            return _jsonable(result)
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.get("/api/logs")
    def logs(
        limit: int = 200,
        level: str | None = None,
        category: str | None = None,
        q: str | None = None,
    ) -> dict[str, Any]:
        entries = service.log.query(limit=limit, level=level, category=category, q=q)
        return {"entries": entries, "seq": service.log_seq()}

    @app.post("/api/export")
    def export(body: ExportBody) -> dict[str, Any]:
        try:
            return service.export(body.model_dump())
        except Exception as exc:  # noqa: BLE001
            _raise_http(exc)
            raise

    @app.post("/api/service/restart")
    def service_restart() -> dict[str, Any]:
        try:
            service.restart()
            return {"ok": True, "state": service.state_value}
        except Exception as exc:  # noqa: BLE001
            service.note_error(str(exc))
            return {"ok": False, "state": service.state_value, "message": str(exc)}

    @app.get("/api/assistant/meta")
    def assistant_meta() -> dict[str, Any]:
        return _jsonable(current_assistant().meta())

    @app.post("/api/assistant/new")
    def assistant_new() -> dict[str, Any]:
        try:
            return _jsonable(current_assistant().new_conversation())
        except AssistantError as exc:
            _raise_assistant_http(exc)
            raise

    @app.get("/api/assistant/sessions/{conversation_id}")
    async def assistant_session(conversation_id: str) -> dict[str, Any]:
        try:
            return _jsonable(await current_assistant().get_session(conversation_id))
        except AssistantError as exc:
            _raise_assistant_http(exc)
            raise

    @app.post("/api/assistant/confirm")
    async def assistant_confirm(body: AssistantConfirmBody) -> dict[str, Any]:
        try:
            return _jsonable(current_assistant().confirm(body.conversation_id, body.call_id, body.approved))
        except AssistantError as exc:
            _raise_assistant_http(exc)
            raise

    @app.post("/api/assistant/chat")
    async def assistant_chat(body: AssistantChatBody):
        svc = current_assistant()
        try:
            turn = await svc.begin_turn(body.conversation_id, body.message)
        except AssistantError as exc:
            _raise_assistant_http(exc)
            raise

        async def event_stream():
            async for event in svc.stream_turn(turn):
                yield {"event": str(event["event"]), "data": _dumps(event["data"])}

        return EventSourceResponse(event_stream(), ping=15)

    @app.get("/api/camera/{name}/mjpeg")
    async def camera_mjpeg(name: str, request: Request):
        if name not in service.camera_names():
            raise HTTPException(status_code=404, detail=f"unknown camera: {name}")
        interval = 1.0 / max(0.5, float(camera_fps))
        # Serve the manager's shared latest frame; tolerate a few preview periods of
        # capture latency so low-rate cameras still show a steady picture.
        max_age_s = max(1.0, interval * 4.0)

        async def frames():
            try:
                # Hold a reference only; frames come from the shared manager cache.
                with service.camera_stream(name):
                    while True:
                        if await request.is_disconnected():
                            break
                        jpeg = await run_in_threadpool(
                            service.camera_frame_jpeg, name, max_age_s=max_age_s
                        )
                        if jpeg:
                            yield (
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpeg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpeg
                                + b"\r\n"
                            )
                        await asyncio.sleep(interval)
            except Exception:  # noqa: BLE001 - stream ends quietly on disconnect/camera error
                return

        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        origin = ws.headers.get("origin", "")
        host = ws.headers.get("host", "")
        if not origin_allowed(origin, host, extra_origins):
            await ws.close(code=1008)
            return
        await ws.accept()
        topics: set[str] = {"state", "log"}
        hello = {
            "t": "hello",
            "protocol": 1,
            "version": version,
            "capabilities": ["state", "log", "control", "camera"],
            "topics": ["state", "log"],
        }
        await ws.send_text(_dumps(hello))
        interval = 1.0 / max(1.0, float(state_hz))
        next_state = time.monotonic()
        last_seq = service.log_seq()

        async def send_error(code: str, message: str, **extra: Any) -> None:
            await ws.send_text(_dumps({"t": "error", "code": code, "message": message, **extra}))

        async def handle(raw: str) -> None:
            nonlocal topics
            try:
                msg = json.loads(raw)
            except (ValueError, TypeError):
                await send_error("invalid_command", "message must be JSON")
                return
            if not isinstance(msg, dict):
                await send_error("invalid_command", "message must be a JSON object")
                return
            kind = msg.get("t")
            if kind == "connect":
                await ws.send_text(_dumps(hello))
            elif kind == "subscribe":
                requested = msg.get("topics")
                if not isinstance(requested, list) or not all(isinstance(t, str) for t in requested):
                    await send_error("invalid_command", "topics must be a list of strings")
                    return
                allowed = {"state", "log"}
                unknown = [t for t in requested if t not in allowed]
                if unknown:
                    await send_error("invalid_command", f"unknown topic(s): {', '.join(unknown)}")
                    return
                topics = set(requested)
                await ws.send_text(_dumps({"t": "subscribed", "topics": sorted(topics)}))
            elif kind == "control":
                action = msg.get("action")
                if not isinstance(action, str) or action not in ("start", "stop", "home", "reset", "estop"):
                    await send_error("invalid_command", f"unknown control action: {action!r}", action=action)
                    return
                result = await run_in_threadpool(service.command, action)
                if result.get("ok"):
                    await ws.send_text(_dumps({"t": "ack", **result}))
                else:
                    await send_error("command_rejected", str(result.get("message", "")), action=action, state=result.get("state"))
            else:
                await send_error("invalid_command", f"unknown message type: {kind!r}")

        try:
            while True:
                timeout = max(0.0, next_state - time.monotonic())
                raw: str | None = None
                try:
                    raw = await asyncio.wait_for(ws.receive_text(), timeout=timeout)
                except asyncio.TimeoutError:
                    raw = None
                if raw is not None:
                    await handle(raw)
                now = time.monotonic()
                if "log" in topics:
                    entries = service.logs_since(last_seq)
                    if entries:
                        for entry in entries:
                            await ws.send_text(_dumps(entry))
                            last_seq = max(last_seq, int(entry.get("seq", last_seq)))
                    else:
                        last_seq = service.log_seq()
                if now >= next_state:
                    next_state = now + interval
                    if "state" in topics:
                        await ws.send_text(_dumps(service.snapshot()))
        except WebSocketDisconnect:
            return
        except RuntimeError:
            return

    if resolved_ui is not None:
        app.mount("/", _SpaStaticFiles(directory=str(resolved_ui), html=True), name="ui")
    else:
        @app.get("/")
        def ui_missing() -> JSONResponse:
            return JSONResponse(
                {"detail": "UI not built; run `pnpm build` in litearm-station/ui or pass --ui-dir"},
                status_code=404,
            )

    return app
