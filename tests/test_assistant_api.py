from __future__ import annotations

import asyncio
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, AsyncIterator

try:
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - optional GUI extra not installed
    FastAPI = Request = None  # type: ignore
    TestClient = None  # type: ignore

try:
    import openai

    HAS_OPENAI = True
except Exception:  # pragma: no cover - optional assistant extra not installed
    openai = None  # type: ignore
    HAS_OPENAI = False

try:
    import agents  # noqa: F401

    HAS_AGENTS = True
except Exception:  # pragma: no cover
    HAS_AGENTS = False

from litearm_station.assistant import events
from litearm_station.assistant.provider import CHAT_SYSTEM_PROMPT, ProviderError
from litearm_station.assistant.service import (
    AssistantService,
    create_assistant_service,
    AssistantUnavailable,
    ConversationBusy,
    ConversationNotFound,
    InvalidRequest,
)
from litearm_station.config import (
    AssistantConfig,
    ConfigError,
    Credentials,
    StationConfig,
    config_from_dict,
    config_to_dict,
    load_credentials,
    save_credentials,
)
from litearm_station.gui.server import create_app

BASE_URL = "http://127.0.0.1:8765"


class StubStation:
    def __init__(self, *, device_id: str = "dev_1", dry_run: bool = False) -> None:
        self.device_id = device_id
        self.dry_run = dry_run
        self.commands: list[str] = []
        self.move_calls: list[tuple[str, dict[str, Any]]] = []

    def snapshot(self) -> dict[str, Any]:
        return {
            "station": {
                "state": "idle",
                "reason": "",
                "dry_run": self.dry_run,
                "driver": {"mode": "fake", "name": "fake", "fault": None},
            },
            "platform": {"device_id": self.device_id, "online": True, "last_error": ""},
            "cameras": [],
        }

    def command(self, action: str) -> dict[str, Any]:
        self.commands.append(action)
        state = "safe_stop" if action in ("estop", "stop") else "idle"
        return {"ok": True, "action": action, "state": state, "message": f"{action} ok"}

    def move_joint(self, **kwargs: Any) -> dict[str, Any]:
        self.move_calls.append(("move_joint", kwargs))
        return {
            "ok": True,
            "action": "move_joint",
            "state": "idle",
            "reason": "move_joint",
            "message": "move_joint",
            "target": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }

    def move_pose(self, pose: Any, *, frame: str | None = None, speed: float | None = None) -> dict[str, Any]:
        self.move_calls.append(("move_pose", {"pose": pose, "frame": frame, "speed": speed}))
        return {
            "ok": True,
            "action": "move_pose",
            "state": "idle",
            "reason": "move_pose",
            "message": "move_pose",
            "target": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "pose": [0.3, 0.0, 0.4, 0.0, 0.0, 0.0],
            "frame": frame or "tool",
            "ik": {"position_error_m": 0.0, "orientation_error_rad": 0.0, "sigma_min": 0.1},
        }

    def motion_info(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
            "q": [0.0, -0.1, 0.0, -0.2, 0.0, 0.1, 0.0],
            "joint_limits": [[-3.14, 3.14]] * 7,
            "speed_limit": 0.5,
            "default_speed": 0.35,
            "pose_ik_available": True,
            "pose_frames": ["tool", "flange"],
            "pose_default_frame": "tool",
            "end_effector": {"frame": "tool", "pose": [0.3, 0.0, 0.4, 0.0, 0.0, 0.0]},
            "can_move_joint": not self.dry_run,
            "can_move_pose": not self.dry_run,
        }


class ChunkProvider:
    name = "stub"
    model = None

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.calls: list[list[dict[str, Any]]] = []

    async def stream(self, messages, tools=None, *, turn=None) -> AsyncIterator[dict[str, Any]]:
        self.calls.append(list(messages))
        for chunk in self.chunks:
            yield events.delta(chunk)


class BlockingProvider:
    """Yields one delta, then waits until the stream is cancelled."""

    name = "blocking"
    model = None

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def stream(self, messages, tools=None, *, turn=None) -> AsyncIterator[dict[str, Any]]:
        yield events.delta("part")
        self.started.set()
        await asyncio.sleep(3600)


class FailingProvider:
    name = "failing"
    model = None

    async def stream(self, messages, tools=None, *, turn=None) -> AsyncIterator[dict[str, Any]]:
        raise RuntimeError("boom")
        yield  # pragma: no cover


class CodedErrorProvider:
    name = "coded"
    model = None

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message

    async def stream(self, messages, tools=None, *, turn=None) -> AsyncIterator[dict[str, Any]]:
        if False:  # pragma: no cover - makes this an async generator
            yield {}
        raise ProviderError(self.code, self.message)


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    parsed: list[tuple[str, dict[str, Any]]] = []
    event: str | None = None
    data_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        if not line:
            if event is not None or data_lines:
                data = json.loads("\n".join(data_lines)) if data_lines else {}
                parsed.append((event or "", data))
            event = None
            data_lines = []
        elif line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())
    if event is not None or data_lines:
        data = json.loads("\n".join(data_lines)) if data_lines else {}
        parsed.append((event or "", data))
    return parsed


class AssistantServiceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._services: list[AssistantService] = []

    async def asyncTearDown(self) -> None:
        for service in self._services:
            await service.aclose()
        self._tmp.cleanup()

    def _service(self, provider=None, station=None, **kwargs) -> AssistantService:
        service = AssistantService(
            station or StubStation(),
            provider=provider if provider is not None else ChunkProvider(["hello ", "world"]),
            home=self.home,
            **kwargs,
        )
        self._services.append(service)
        return service

    async def test_new_conversation_welcome_depends_on_binding(self) -> None:
        bound = self._service(station=StubStation(device_id="dev_1"))
        created = bound.new_conversation()
        self.assertRegex(created["conversation_id"], r"^[A-Za-z0-9_-]{1,64}$")
        self.assertTrue(any("机械臂" in line for line in created["welcome"]))

        unbound = self._service(station=StubStation(device_id=""))
        created_unbound = unbound.new_conversation()
        self.assertTrue(any("绑定" in line for line in created_unbound["welcome"]))

    async def test_stream_turn_emits_events_and_persists_in_sqlite(self) -> None:
        provider = ChunkProvider(["你好", "，", "世界"])
        service = self._service(provider)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "  ping  ")
        emitted = [event async for event in service.stream_turn(turn)]
        self.assertEqual([e["event"] for e in emitted], ["delta", "delta", "delta", "done"])
        self.assertEqual("".join(e["data"]["text"] for e in emitted[:-1]), "你好，世界")
        self.assertEqual(emitted[-1]["data"]["message"], {"role": "assistant", "content": "你好，世界"})
        self.assertFalse(service.is_active(cid))
        self.assertEqual(provider.calls[0][-1], {"role": "user", "content": "ping"})

        session = await service.get_session(cid)
        self.assertEqual(
            session["messages"],
            [
                {"role": "user", "content": "ping"},
                {"role": "assistant", "content": "你好，世界"},
            ],
        )
        self.assertTrue((self.home / "assistant" / "sessions.db").is_file())
        self.assertEqual(list((self.home / "assistant").glob("*.json")), [])

    async def test_busy_conversation_is_rejected_until_stream_closes(self) -> None:
        service = self._service(BlockingProvider())
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "hi")
        with self.assertRaises(ConversationBusy):
            await service.begin_turn(cid, "again")

        stream = service.stream_turn(turn)
        first = await stream.__anext__()
        self.assertEqual(first["event"], "delta")
        await stream.aclose()

        self.assertFalse(service.is_active(cid))
        messages = (await service.get_session(cid))["messages"]
        self.assertEqual(messages[-1], {"role": "assistant", "content": "part"})
        await service.begin_turn(cid, "next")
        self.assertTrue(service.is_active(cid))

    async def test_provider_errors_become_error_events(self) -> None:
        service = self._service(FailingProvider())
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "hi")
        emitted = [event async for event in service.stream_turn(turn)]
        self.assertEqual(emitted[0]["event"], "error")
        self.assertEqual(emitted[0]["data"]["code"], "provider_error")
        self.assertIn("boom", emitted[0]["data"]["message"])
        self.assertFalse(service.is_active(cid))
        # The user message stays persisted; no assistant message was produced.
        self.assertEqual((await service.get_session(cid))["messages"], [{"role": "user", "content": "hi"}])

        coded = self._service(CodedErrorProvider("provider_timeout", "slow endpoint"))
        cid2 = coded.new_conversation()["conversation_id"]
        turn2 = await coded.begin_turn(cid2, "hi")
        emitted2 = [event async for event in coded.stream_turn(turn2)]
        self.assertEqual(emitted2[0]["data"]["code"], "provider_timeout")

    async def test_validation_errors(self) -> None:
        service = self._service()
        cid = service.new_conversation()["conversation_id"]
        with self.assertRaises(InvalidRequest):
            await service.begin_turn(cid, "   ")
        with self.assertRaises(InvalidRequest):
            await service.begin_turn(cid, "x" * 9000)
        with self.assertRaises(InvalidRequest):
            await service.begin_turn("../escape", "hi")
        with self.assertRaises(ConversationNotFound):
            await service.begin_turn("nope", "hi")
        with self.assertRaises(ConversationNotFound):
            await service.get_session("nope")

        disabled = self._service(provider=None, enabled=False, reason="disabled")
        disabled_cid = disabled.new_conversation()["conversation_id"]
        with self.assertRaises(AssistantUnavailable):
            await disabled.begin_turn(disabled_cid, "hi")
        self.assertFalse(disabled.meta()["configured"])

        result = service.confirm(cid, "call_1", True)
        self.assertFalse(result["ok"])
        self.assertEqual(result["code"], "no_pending_confirmation")

    async def test_confirmation_gate_wakes_on_confirm_and_times_out(self) -> None:
        service = self._service()
        cid = service.new_conversation()["conversation_id"]

        waiter = asyncio.create_task(service.request_confirmation(cid, "call_1", timeout_s=5))
        for _ in range(50):
            if (cid, "call_1") in service._pending:
                break
            await asyncio.sleep(0)
        result = service.confirm(cid, "call_1", True)
        self.assertTrue(result["ok"])
        self.assertTrue(await waiter)

        rejected = asyncio.create_task(service.request_confirmation(cid, "call_2", timeout_s=5))
        for _ in range(50):
            if (cid, "call_2") in service._pending:
                break
            await asyncio.sleep(0)
        self.assertTrue(service.confirm(cid, "call_2", False)["ok"])
        self.assertFalse(await rejected)

        self.assertFalse(await service.request_confirmation(cid, "call_3", timeout_s=0.05))

        pending = asyncio.create_task(service.request_confirmation(cid, "call_4", timeout_s=5))
        for _ in range(50):
            if (cid, "call_4") in service._pending:
                break
            await asyncio.sleep(0)
        service._release_confirmations(cid)
        with self.assertRaises(asyncio.CancelledError):
            await pending

    async def test_history_is_trimmed_before_reaching_provider(self) -> None:
        provider = ChunkProvider(["ok"])
        service = self._service(provider, max_history_messages=2)
        cid = service.new_conversation()["conversation_id"]
        first = await service.begin_turn(cid, "u1")
        _ = [event async for event in service.stream_turn(first)]
        second = await service.begin_turn(cid, "u2")
        _ = [event async for event in service.stream_turn(second)]
        # Full history is persisted ...
        messages = (await service.get_session(cid))["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
        # ... while only the last two messages (plus the new user message) reach the provider.
        self.assertEqual(provider.calls[-1], [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "u2"}])


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class AssistantApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self.provider = ChunkProvider(["echo ", "reply"])
        self.service = AssistantService(StubStation(), provider=self.provider, home=self.home)
        self.app = create_app(StubStation(), ui_dir=self.home / "no-ui", assistant=self.service)
        self.client = TestClient(self.app, base_url=BASE_URL)

    def tearDown(self) -> None:
        self.client.close()
        self._tmp.cleanup()

    def _new(self) -> str:
        res = self.client.post("/api/assistant/new")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("welcome", body)
        return str(body["conversation_id"])

    def test_meta(self) -> None:
        res = self.client.get("/api/assistant/meta")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.json(),
            {"enabled": True, "configured": True, "mode": "stub", "model": None, "reason": ""},
        )

    def test_new_session_and_chat_sse_roundtrip(self) -> None:
        cid = self._new()
        res = self.client.get(f"/api/assistant/sessions/{cid}")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["messages"], [])
        self.assertTrue(res.json()["welcome"])

        res = self.client.post("/api/assistant/chat", json={"conversation_id": cid, "message": "你好"})
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.headers["content-type"].startswith("text/event-stream"))
        parsed = parse_sse(res.text)
        self.assertEqual([name for name, _ in parsed], ["delta", "delta", "done"])
        self.assertEqual("".join(data["text"] for name, data in parsed if name == "delta"), "echo reply")
        self.assertEqual(parsed[-1][1]["message"], {"role": "assistant", "content": "echo reply"})

        session = self.client.get(f"/api/assistant/sessions/{cid}").json()
        self.assertEqual(
            session["messages"],
            [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "echo reply"},
            ],
        )
        self.client.post("/api/assistant/chat", json={"conversation_id": cid, "message": "再来"})
        self.assertEqual(len(self.provider.calls[-1]), 3)
        self.assertEqual(self.provider.calls[-1][-1], {"role": "user", "content": "再来"})

    def test_chat_error_statuses(self) -> None:
        cid = self._new()
        res = self.client.post("/api/assistant/chat", json={"conversation_id": cid, "message": "  "})
        self.assertEqual(res.status_code, 400)
        res = self.client.post("/api/assistant/chat", json={"conversation_id": "missing", "message": "hi"})
        self.assertEqual(res.status_code, 404)
        res = self.client.get("/api/assistant/sessions/not-a-known-id")
        self.assertEqual(res.status_code, 404)
        res = self.client.get("/api/assistant/sessions/" + "a" * 65)
        self.assertEqual(res.status_code, 400)

    def test_confirm_without_pending_call(self) -> None:
        cid = self._new()
        res = self.client.post(
            "/api/assistant/confirm",
            json={"conversation_id": cid, "call_id": "call_1", "approved": True},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["code"], "no_pending_confirmation")

    def test_disabled_factory_degrades_gracefully(self) -> None:
        class ConfigStation(StubStation):
            def __init__(self, cfg: StationConfig, creds: Credentials) -> None:
                super().__init__()
                self.cfg = cfg
                self.creds = creds

        cfg = StationConfig()
        cfg.assistant = AssistantConfig(enabled=False)
        app_off = create_app(ConfigStation(cfg, Credentials()), ui_dir=self.home / "no-ui")
        with TestClient(app_off, base_url=BASE_URL) as client:
            meta = client.get("/api/assistant/meta").json()
            self.assertFalse(meta["enabled"])
            self.assertFalse(meta["configured"])
            self.assertEqual(meta["mode"], "disabled")
            cid = client.post("/api/assistant/new").json()["conversation_id"]
            res = client.post("/api/assistant/chat", json={"conversation_id": cid, "message": "hi"})
            self.assertEqual(res.status_code, 503)

        cfg.assistant = AssistantConfig(enabled=True, base_url="https://api.example.com/v1", model="m")
        app_nokey = create_app(ConfigStation(cfg, Credentials()), ui_dir=self.home / "no-ui")
        with TestClient(app_nokey, base_url=BASE_URL) as client:
            meta = client.get("/api/assistant/meta").json()
            self.assertTrue(meta["enabled"])
            self.assertFalse(meta["configured"])
            self.assertEqual(meta["reason"], "api_key_missing")


class ConfigAssistantTest(unittest.TestCase):
    def test_assistant_config_round_trip_and_validation(self) -> None:
        cfg = config_from_dict(
            {
                "assistant": {
                    "enabled": True,
                    "base_url": "https://api.deepseek.com/v1",
                    "model": "deepseek-chat",
                    "max_steps": 4,
                    "temperature": 0.1,
                }
            }
        )
        self.assertTrue(cfg.assistant.enabled)
        self.assertEqual(cfg.assistant.model, "deepseek-chat")
        self.assertEqual(cfg.assistant.max_steps, 4)
        dumped = config_to_dict(cfg)
        self.assertEqual(dumped["assistant"]["base_url"], "https://api.deepseek.com/v1")
        self.assertEqual(config_from_dict(dumped).assistant, cfg.assistant)

        with self.assertRaises(ConfigError):
            config_from_dict({"assistant": {"enabled": True, "base_url": "", "model": ""}})
        with self.assertRaises(ConfigError):
            config_from_dict({"assistant": {"enabled": True, "base_url": "ftp://x", "model": "m"}})
        with self.assertRaises(ConfigError):
            config_from_dict({"assistant": {"temperature": 5}})
        with self.assertRaises(ConfigError):
            config_from_dict({"assistant": {"unknown": 1}})

    def test_credentials_round_trip_preserves_assistant_key(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "credentials"
            creds = Credentials(api_key="lta_key", assistant_api_key="sk-assistant")
            save_credentials(creds, path)
            self.assertIn("LITEARM_ASSISTANT_API_KEY=sk-assistant", path.read_text())
            loaded = load_credentials(path)
            self.assertEqual(loaded.assistant_api_key, "sk-assistant")
            self.assertEqual(loaded, creds)


# -- fake OpenAI-compatible server ---------------------------------------------


def _chunk(delta: dict[str, Any], finish: str | None = None) -> str:
    payload = {
        "id": "1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "stub-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return "data: " + json.dumps(payload) + "\n\n"


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class StubLLMServer:
    """Tiny local OpenAI-compatible ``/chat/completions`` server for tests."""

    def __init__(self, handler, *, path: str = "/v1/chat/completions") -> None:
        import uvicorn

        self.handler = handler
        self.requests: list[dict[str, Any]] = []
        self.auth_headers: list[str] = []
        app = FastAPI()

        @app.post(path)
        async def chat(request: Request):
            body = await request.json()
            self.requests.append(body)
            self.auth_headers.append(request.headers.get("authorization", ""))
            response = self.handler(body)
            if asyncio.iscoroutine(response):
                response = await response
            return response

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        self._server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="critical")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self._server.started:
            raise RuntimeError("stub LLM server failed to start")

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)

    def text_stream(self, pieces: list[str], *, delay: float = 0.0):
        from fastapi.responses import StreamingResponse

        async def gen():
            for piece in pieces:
                yield _chunk({"content": piece})
                if delay:
                    await asyncio.sleep(delay)
            yield _chunk({}, finish="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    def tool_call_stream(self, name: str, arguments: str = "{}", call_id: str = "call_1"):
        from fastapi.responses import StreamingResponse

        async def gen():
            yield _chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": ""},
                        }
                    ],
                }
            )
            yield _chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]})
            yield _chunk({}, finish="tool_calls")
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@unittest.skipUnless(HAS_OPENAI, "openai package not installed")
class ChatProviderTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._servers: list[StubLLMServer] = []
        self._services: list[AssistantService] = []

    async def asyncTearDown(self) -> None:
        for service in self._services:
            await service.aclose()
        for server in self._servers:
            server.close()
        self._tmp.cleanup()

    def _server(self, handler) -> StubLLMServer:
        server = StubLLMServer(handler)
        self._servers.append(server)
        return server

    def _provider(self, base_url: str, **kwargs):
        from litearm_station.assistant.provider import ChatProvider

        kwargs.setdefault("timeout_s", 10.0)
        return ChatProvider(
            base_url=base_url,
            api_key="test-key",
            model="stub-model",
            http_client=openai.DefaultAsyncHttpxClient(trust_env=False),
            **kwargs,
        )

    def _service(self, provider, station=None, **kwargs) -> AssistantService:
        service = AssistantService(
            station or StubStation(), provider=provider, home=self.home, **kwargs
        )
        self._services.append(service)
        return service

    async def _run_turn(self, service: AssistantService, message: str = "你好"):
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, message)
        emitted = [event async for event in service.stream_turn(turn)]
        return cid, emitted

    async def test_streams_chat_completion_deltas_through_service(self) -> None:
        server = self._server(lambda body: server.text_stream(["你好", "，世界"]))
        service = self._service(self._provider(server.base_url))
        cid, emitted = await self._run_turn(service, "你好")
        self.assertEqual([e["event"] for e in emitted], ["delta", "delta", "done"])
        self.assertEqual("".join(e["data"]["text"] for e in emitted[:-1]), "你好，世界")
        self.assertEqual(emitted[-1]["data"]["message"], {"role": "assistant", "content": "你好，世界"})

        request = server.requests[0]
        self.assertEqual(request["model"], "stub-model")
        self.assertTrue(request["stream"])
        self.assertEqual(request["temperature"], 0.2)
        self.assertNotIn("tools", request)
        self.assertEqual(request["messages"][0], {"role": "system", "content": CHAT_SYSTEM_PROMPT})
        self.assertEqual(request["messages"][1], {"role": "user", "content": "你好"})

        messages = (await service.get_session(cid))["messages"]
        self.assertEqual(messages, [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好，世界"}])

    async def test_auth_error_maps_to_provider_auth(self) -> None:
        from fastapi.responses import JSONResponse

        def handler(body):
            return JSONResponse(
                {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error", "code": "invalid_api_key"}},
                status_code=401,
            )

        server = self._server(handler)
        service = self._service(self._provider(server.base_url))
        _cid, emitted = await self._run_turn(service)
        self.assertEqual(emitted[0]["event"], "error")
        self.assertEqual(emitted[0]["data"]["code"], "provider_auth")
        self.assertFalse(service.is_active(_cid))

    async def test_timeout_maps_to_provider_timeout(self) -> None:
        async def slow(body):
            await asyncio.sleep(1.0)
            return "data: [DONE]\n\n"

        server = self._server(lambda body: slow(body))
        service = self._service(self._provider(server.base_url, timeout_s=0.15))
        _cid, emitted = await self._run_turn(service)
        self.assertEqual(emitted[0]["event"], "error")
        self.assertEqual(emitted[0]["data"]["code"], "provider_timeout")

    async def test_connection_error_maps_to_provider_unavailable(self) -> None:
        base_url = f"http://127.0.0.1:{_free_port()}/v1"
        service = self._service(self._provider(base_url, timeout_s=1.0))
        _cid, emitted = await self._run_turn(service)
        self.assertEqual(emitted[0]["event"], "error")
        self.assertEqual(emitted[0]["data"]["code"], "provider_unavailable")

    async def test_cancel_mid_stream_persists_partial_and_releases_conversation(self) -> None:
        server = self._server(lambda body: server.text_stream([f"p{i} " for i in range(60)], delay=0.02))
        service = self._service(self._provider(server.base_url))
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "long")
        stream = service.stream_turn(turn)
        first = await stream.__anext__()
        self.assertEqual(first["event"], "delta")
        await stream.aclose()
        self.assertFalse(service.is_active(cid))
        messages = (await service.get_session(cid))["messages"]
        self.assertEqual(messages[0], {"role": "user", "content": "long"})
        self.assertEqual(messages[-1]["role"], "assistant")
        self.assertTrue(messages[-1]["content"].startswith("p0"))

    async def test_history_trimming_limits_messages_sent_to_provider(self) -> None:
        server = self._server(lambda body: server.text_stream(["ok"]))
        service = self._service(self._provider(server.base_url), max_history_messages=2)
        cid = service.new_conversation()["conversation_id"]
        for text in ("u1", "u2"):
            turn = await service.begin_turn(cid, text)
            _ = [event async for event in service.stream_turn(turn)]
        sent = server.requests[-1]["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual([m["role"] for m in sent[1:]], ["assistant", "user"])
        self.assertEqual(sent[-1]["content"], "u2")


@unittest.skipUnless(HAS_AGENTS and HAS_OPENAI, "openai-agents package not installed")
class AgentProviderTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._servers: list[StubLLMServer] = []
        self._services: list[AssistantService] = []

    async def asyncTearDown(self) -> None:
        for service in self._services:
            await service.aclose()
        for server in self._servers:
            server.close()
        self._tmp.cleanup()

    def _server(self, handler) -> StubLLMServer:
        server = StubLLMServer(handler)
        self._servers.append(server)
        return server

    def _service(self, server: StubLLMServer, station: StubStation | None = None) -> AssistantService:
        from litearm_station.assistant.agent import AgentProvider

        provider = AgentProvider(
            station=station or StubStation(),
            base_url=server.base_url,
            api_key="test-key",
            model="stub-model",
            max_steps=4,
            timeout_s=10.0,
            http_client=openai.DefaultAsyncHttpxClient(trust_env=False),
        )
        service = AssistantService(
            station or StubStation(), provider=provider, home=self.home, confirmation_timeout_s=5.0
        )
        self._services.append(service)
        return service

    async def test_safe_tool_flow_and_request_contract(self) -> None:
        station = StubStation()
        server = self._server(
            lambda body: server.tool_call_stream("get_status")
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["机械臂", "空闲"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "现在什么状态？")
        emitted = [event async for event in service.stream_turn(turn)]

        names = [e["event"] for e in emitted]
        self.assertEqual(names, ["tool_call", "tool_result", "delta", "delta", "done"])
        self.assertEqual(emitted[0]["data"]["name"], "get_status")
        self.assertEqual(emitted[0]["data"]["risk"], "safe")
        self.assertTrue(emitted[1]["data"]["ok"])
        self.assertIn("state=idle", emitted[1]["data"]["summary"])
        self.assertEqual(emitted[-1]["data"]["message"], {"role": "assistant", "content": "机械臂空闲"})
        self.assertEqual(station.commands, [])

        first = server.requests[0]
        self.assertEqual(first["messages"][0]["role"], "system")
        self.assertIn("LiteArm", first["messages"][0]["content"])
        tool_names = {tool["function"]["name"] for tool in first["tools"]}
        self.assertEqual(
            tool_names,
            {"get_status", "estop", "stop", "start", "home", "reset", "move_joint", "move_pose"},
        )
        second = server.requests[1]
        self.assertEqual(second["messages"][-1]["role"], "tool")
        self.assertIn("idle", str(second["messages"][-1]["content"]))

        session = await service.get_session(cid)
        self.assertEqual(
            session["messages"],
            [{"role": "user", "content": "现在什么状态？"}, {"role": "assistant", "content": "机械臂空闲"}],
        )

    async def test_safe_action_estop_executes_without_confirmation(self) -> None:
        station = StubStation()
        server = self._server(
            lambda body: server.tool_call_stream("estop")
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["已急停"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "急停")
        emitted = [event async for event in service.stream_turn(turn)]
        names = [e["event"] for e in emitted]
        self.assertNotIn("confirm_required", names)
        self.assertEqual(names[:2], ["tool_call", "tool_result"])
        self.assertEqual(emitted[0]["data"]["name"], "estop")
        self.assertEqual(emitted[0]["data"]["risk"], "safe")
        self.assertTrue(emitted[1]["data"]["ok"])
        self.assertEqual(station.commands, ["estop"])
        self.assertEqual(emitted[-1]["event"], "done")

    async def _run_confirmed(self, action: str, approved: bool):
        station = StubStation()
        server = self._server(
            lambda body: server.tool_call_stream(action)
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["完成"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, f"请{action}")
        emitted: list[dict[str, Any]] = []
        confirm_seen = asyncio.Event()

        async def consume():
            async for event in service.stream_turn(turn):
                emitted.append(event)
                if event["event"] == "confirm_required":
                    confirm_seen.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(confirm_seen.wait(), timeout=5)
        confirm = next(e for e in emitted if e["event"] == "confirm_required")
        self.assertEqual(confirm["data"]["name"], action)
        self.assertTrue(confirm["data"]["description"])
        result = service.confirm(cid, confirm["data"]["call_id"], approved)
        self.assertTrue(result["ok"])
        await asyncio.wait_for(task, timeout=5)
        return emitted, station, server

    async def test_confirm_action_approved_executes_command(self) -> None:
        emitted, station, server = await self._run_confirmed("home", True)
        names = [e["event"] for e in emitted]
        self.assertEqual(names[:3], ["tool_call", "confirm_required", "tool_result"])
        self.assertEqual(emitted[0]["data"]["risk"], "confirm")
        self.assertTrue(emitted[2]["data"]["ok"])
        self.assertEqual(station.commands, ["home"])
        self.assertEqual(emitted[-1]["event"], "done")
        # The model received the tool output and was called again for the final answer.
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.requests[1]["messages"][-1]["role"], "tool")
        self.assertIn("home ok", str(server.requests[1]["messages"][-1]["content"]))

    async def test_confirm_action_rejected_does_not_execute(self) -> None:
        emitted, station, server = await self._run_confirmed("home", False)
        self.assertEqual(station.commands, [])
        self.assertIn("confirm_required", [e["event"] for e in emitted])
        result_event = next(e for e in emitted if e["event"] == "tool_result")
        self.assertFalse(result_event["data"]["ok"])
        self.assertIn("取消", result_event["data"]["summary"])
        self.assertEqual(emitted[-1]["event"], "done")
        self.assertIn("取消", str(server.requests[1]["messages"][-1]["content"]))

    async def test_dry_run_skips_confirmation_and_motion(self) -> None:
        station = StubStation(dry_run=True)
        server = self._server(
            lambda body: server.tool_call_stream("home")
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["当前为只读模式"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "回零")
        emitted = [event async for event in service.stream_turn(turn)]
        names = [e["event"] for e in emitted]
        self.assertNotIn("confirm_required", names)
        self.assertEqual(names[:2], ["tool_call", "tool_result"])
        self.assertFalse(emitted[1]["data"]["ok"])
        self.assertIn("dry-run", emitted[1]["data"]["summary"])
        self.assertEqual(station.commands, [])
        self.assertEqual(emitted[-1]["event"], "done")

    async def _run_move_tool(self, tool: str, arguments: dict[str, Any], approved: bool = True):
        station = StubStation()
        payload = json.dumps(arguments)
        server = self._server(
            lambda body: server.tool_call_stream(tool, payload)
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["完成"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, f"请{tool}")
        emitted: list[dict[str, Any]] = []
        confirm_seen = asyncio.Event()

        async def consume():
            async for event in service.stream_turn(turn):
                emitted.append(event)
                if event["event"] == "confirm_required":
                    confirm_seen.set()

        task = asyncio.create_task(consume())
        partial_rpy = any(arguments.get(k) is not None for k in ("roll", "pitch", "yaw")) and not all(
            arguments.get(k) is not None for k in ("roll", "pitch", "yaw")
        )
        if partial_rpy:
            await asyncio.wait_for(task, timeout=5)
            return emitted, station, server
        await asyncio.wait_for(confirm_seen.wait(), timeout=5)
        confirm = next(e for e in emitted if e["event"] == "confirm_required")
        service.confirm(cid, confirm["data"]["call_id"], approved)
        await asyncio.wait_for(task, timeout=5)
        return emitted, station, server

    async def test_move_joint_tool_confirm_payload_and_execution(self) -> None:
        args = {"joints": {"joint1": 0.2, "joint4": -0.1}, "speed": 0.2}
        emitted, station, _server = await self._run_move_tool("move_joint", args, True)
        names = [e["event"] for e in emitted]
        self.assertEqual(names[:3], ["tool_call", "confirm_required", "tool_result"])
        call_event = emitted[0]
        self.assertEqual(call_event["data"]["name"], "move_joint")
        self.assertEqual(call_event["data"]["risk"], "confirm")
        self.assertEqual(call_event["data"]["args"], args)
        confirm = emitted[1]["data"]
        self.assertEqual(confirm["name"], "move_joint")
        self.assertEqual(confirm["args"], args)
        self.assertIn("关节目标", confirm["description"])
        self.assertIn("0.2", confirm["description"])
        self.assertTrue(emitted[2]["data"]["ok"])
        self.assertEqual(
            station.move_calls,
            [("move_joint", {"joints": {"joint1": 0.2, "joint4": -0.1}, "speed": 0.2})],
        )

    async def test_move_joint_tool_list_form_and_rejection(self) -> None:
        joints = [0.0, -0.1, 0.0, -0.2, 0.0, 0.1, 0.0]
        emitted, station, _server = await self._run_move_tool("move_joint", {"joints": joints}, False)
        self.assertEqual(station.move_calls, [])
        result = next(e for e in emitted if e["event"] == "tool_result")
        self.assertFalse(result["data"]["ok"])
        self.assertIn("取消", result["data"]["summary"])
        # Same arguments approved -> called with the list form.
        emitted, station, _server = await self._run_move_tool("move_joint", {"joints": joints}, True)
        self.assertEqual(station.move_calls, [("move_joint", {"joints": joints})])

    async def test_move_joint_dry_run_skips_confirmation(self) -> None:
        station = StubStation(dry_run=True)
        payload = json.dumps({"joints": {"joint1": 0.2}})
        server = self._server(
            lambda body: server.tool_call_stream("move_joint", payload)
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["只读模式"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "移动到关节 1 = 0.2")
        emitted = [event async for event in service.stream_turn(turn)]
        names = [e["event"] for e in emitted]
        self.assertNotIn("confirm_required", names)
        self.assertEqual(names[:2], ["tool_call", "tool_result"])
        self.assertFalse(emitted[1]["data"]["ok"])
        self.assertIn("dry-run", emitted[1]["data"]["summary"])
        self.assertEqual(station.move_calls, [])

    async def test_move_pose_tool_confirm_payload_keep_orientation(self) -> None:
        args = {"x": 0.3, "y": 0.0, "z": 0.4}
        emitted, station, _server = await self._run_move_tool("move_pose", args, True)
        confirm = emitted[1]["data"]
        self.assertEqual(confirm["name"], "move_pose")
        self.assertEqual(confirm["args"], args)
        self.assertIn("保持当前姿态", confirm["description"])
        self.assertEqual(
            station.move_calls,
            [("move_pose", {"pose": {"x": 0.3, "y": 0.0, "z": 0.4}, "frame": None, "speed": None})],
        )

    async def test_move_pose_tool_full_pose_frame_and_speed(self) -> None:
        args = {
            "x": 0.3,
            "y": 0.0,
            "z": 0.4,
            "roll": 3.14,
            "pitch": 0.0,
            "yaw": 0.0,
            "frame": "flange",
            "speed": 0.15,
        }
        emitted, station, _server = await self._run_move_tool("move_pose", args, True)
        confirm = emitted[1]["data"]
        self.assertEqual(confirm["args"], args)
        self.assertIn("rpy", confirm["description"])
        self.assertIn("flange", confirm["description"])
        pose = {k: args[k] for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        self.assertEqual(
            station.move_calls,
            [("move_pose", {"pose": pose, "frame": "flange", "speed": 0.15})],
        )

    async def test_move_pose_tool_rejects_partial_rpy(self) -> None:
        args = {"x": 0.3, "y": 0.0, "z": 0.4, "roll": 0.1}
        emitted, station, _server = await self._run_move_tool("move_pose", args, True)
        names = [e["event"] for e in emitted]
        self.assertNotIn("confirm_required", names)
        result = next(e for e in emitted if e["event"] == "tool_result")
        self.assertFalse(result["data"]["ok"])
        self.assertIn("roll", result["data"]["summary"])
        self.assertEqual(station.move_calls, [])

    async def test_get_status_includes_motion_info(self) -> None:
        station = StubStation()
        server = self._server(
            lambda body: server.tool_call_stream("get_status")
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["空闲"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "状态")
        emitted = [event async for event in service.stream_turn(turn)]
        self.assertEqual(emitted[0]["event"], "tool_call")
        tool_payload = json.loads(str(server.requests[1]["messages"][-1]["content"]))
        self.assertIn("joint_names", tool_payload)
        self.assertIn("joint_limits", tool_payload)
        self.assertIn("speed_limit", tool_payload)
        self.assertTrue(tool_payload["pose_ik_available"])
        self.assertEqual(tool_payload["pose_frames"], ["tool", "flange"])
        self.assertIn("end_effector", tool_payload)
        self.assertTrue(tool_payload["can_move_joint"])
        self.assertTrue(tool_payload["can_move_pose"])
        self.assertEqual(tool_payload["q"], [0.0, -0.1, 0.0, -0.2, 0.0, 0.1, 0.0])

    async def test_cancel_while_awaiting_confirmation_releases_conversation(self) -> None:
        station = StubStation()
        server = self._server(
            lambda body: server.tool_call_stream("home")
            if body["messages"][-1]["role"] == "user"
            else server.text_stream(["完成"])
        )
        service = self._service(server, station)
        cid = service.new_conversation()["conversation_id"]
        turn = await service.begin_turn(cid, "回零")
        confirm_seen = asyncio.Event()

        async def consume():
            async for event in service.stream_turn(turn):
                if event["event"] == "confirm_required":
                    confirm_seen.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(confirm_seen.wait(), timeout=5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        for _ in range(100):
            if (cid, "call") not in service._pending and not service.is_active(cid):
                break
            await asyncio.sleep(0.01)
        self.assertFalse(service.is_active(cid))
        self.assertEqual(service._pending, {})
        self.assertEqual(station.commands, [])


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
@unittest.skipUnless(HAS_AGENTS and HAS_OPENAI, "openai-agents package not installed")
class AgentApiTest(unittest.TestCase):
    def setUp(self) -> None:
        from litearm_station.assistant.agent import AgentProvider

        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self.station = StubStation()
        self.server = StubLLMServer(
            lambda body: self.server.tool_call_stream("get_status")
            if body["messages"][-1]["role"] == "user"
            else self.server.text_stream(["状态正常"])
        )
        self.provider = AgentProvider(
            station=self.station,
            base_url=self.server.base_url,
            api_key="test-key",
            model="stub-model",
            http_client=openai.DefaultAsyncHttpxClient(trust_env=False),
        )
        self.service = AssistantService(self.station, provider=self.provider, home=self.home)
        self.app = create_app(self.station, ui_dir=self.home / "no-ui", assistant=self.service)
        self.client = TestClient(self.app, base_url=BASE_URL)

    def tearDown(self) -> None:
        self.client.close()
        self.server.close()
        self._tmp.cleanup()

    def test_factory_builds_agent_from_config_and_credentials(self) -> None:
        import os
        from unittest.mock import patch

        class ConfigStation(StubStation):
            def __init__(self, cfg: StationConfig, creds: Credentials) -> None:
                super().__init__()
                self.cfg = cfg
                self.creds = creds

        cfg = StationConfig()
        cfg.assistant = AssistantConfig(
            enabled=True,
            base_url=self.server.base_url,
            model="stub-model",
            allow_direct=True,
            timeout_s=10.0,
        )
        station = ConfigStation(cfg, Credentials(assistant_api_key="test-key"))
        with patch.dict(os.environ, {"LITEARM_HOME": str(self.home)}):
            app = create_app(station, ui_dir=self.home / "no-ui")
            with TestClient(app, base_url=BASE_URL) as client:
                meta = client.get("/api/assistant/meta").json()
                self.assertTrue(meta["enabled"])
                self.assertTrue(meta["configured"])
                self.assertEqual(meta["mode"], "direct")
                self.assertEqual(meta["model"], "stub-model")
                cid = client.post("/api/assistant/new").json()["conversation_id"]
                res = client.post("/api/assistant/chat", json={"conversation_id": cid, "message": "状态？"})
                self.assertEqual(res.status_code, 200)
                parsed = parse_sse(res.text)
                self.assertEqual(parsed[-1][0], "done")
                self.assertEqual(parsed[-1][1]["message"]["content"], "状态正常")

    def test_platform_mode_derives_gateway_path_and_uses_device_token(self) -> None:
        server = StubLLMServer(
            lambda body: server.text_stream(["平台", "回复"]),
            path="/v1/assistant/chat/completions",
        )
        try:
            cfg = StationConfig()
            cfg.assistant = AssistantConfig(enabled=True, model="assistant-default")

            class ConfigStation(StubStation):
                def __init__(self, cfg: StationConfig, creds: Credentials) -> None:
                    super().__init__()
                    self.cfg = cfg
                    self.creds = creds

            station = ConfigStation(
                cfg,
                Credentials(
                    api_key="lta_dev_token",
                    gateway_url=f"http://127.0.0.1:{server.port}",
                    assistant_api_key="sk-vendor-should-not-be-used",
                ),
            )
            service = create_assistant_service(station, home=self.home)
            meta = service.meta()
            self.assertTrue(meta["configured"])
            self.assertEqual(meta["mode"], "platform")
            self.assertEqual(meta["model"], "assistant-default")

            async def run() -> list[dict[str, Any]]:
                cid = service.new_conversation()["conversation_id"]
                turn = await service.begin_turn(cid, "你好")
                return [event async for event in service.stream_turn(turn)]

            emitted = asyncio.run(run())
            self.assertEqual(emitted[-1]["event"], "done")
            self.assertEqual(emitted[-1]["data"]["message"]["content"], "平台回复")
            self.assertEqual(server.requests[-1]["model"], "assistant-default")
            self.assertEqual(server.auth_headers[-1], "Bearer lta_dev_token")
            asyncio.run(service.aclose())
        finally:
            server.close()

    def test_agent_tool_call_over_http_sse_and_session(self) -> None:
        cid = self.client.post("/api/assistant/new").json()["conversation_id"]
        res = self.client.post("/api/assistant/chat", json={"conversation_id": cid, "message": "状态？"})
        self.assertEqual(res.status_code, 200)
        parsed = parse_sse(res.text)
        names = [name for name, _ in parsed]
        self.assertEqual(names[:2], ["tool_call", "tool_result"])
        self.assertIn("done", names)
        self.assertEqual(parsed[-1][1]["message"], {"role": "assistant", "content": "状态正常"})

        session = self.client.get(f"/api/assistant/sessions/{cid}").json()
        self.assertEqual(
            session["messages"],
            [{"role": "user", "content": "状态？"}, {"role": "assistant", "content": "状态正常"}],
        )
        meta = self.client.get("/api/assistant/meta").json()
        self.assertEqual(meta["mode"], "agent")
        self.assertEqual(meta["model"], "stub-model")


if __name__ == "__main__":
    unittest.main()
