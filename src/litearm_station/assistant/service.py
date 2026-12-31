"""Assistant service: conversations, streaming turns, cancellation and approvals.

Conversation history is stored with the Agents SDK ``SQLiteSession`` under
``~/.litearm/assistant/sessions.db``.  Providers are pluggable: ``ChatProvider``
(plain OpenAI-compatible chat) or ``AgentProvider`` (Agents SDK tool calling);
both speak the frozen SSE event protocol from ``events.py``.
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

from ..config import home_dir
from . import events
from .endpoint import resolve_endpoint
from .provider import EchoProvider, Provider, ProviderError, TurnContext

CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_MESSAGE_CHARS = 8000
DEFAULT_MAX_HISTORY_MESSAGES = 40
DEFAULT_MAX_HISTORY_CHARS = 12000
DEFAULT_CONFIRMATION_TIMEOUT_S = 60.0


class AssistantError(Exception):
    """Base class for assistant request errors."""


class InvalidRequest(AssistantError):
    """Malformed conversation id / message (HTTP 400)."""


class ConversationNotFound(AssistantError):
    """Unknown conversation id (HTTP 404)."""


class ConversationBusy(AssistantError):
    """A turn is already streaming for this conversation (HTTP 409)."""


class AssistantUnavailable(AssistantError):
    """Assistant is disabled or has no configured provider (HTTP 503)."""


@dataclass
class Turn:
    conversation_id: str
    user_message: str


def _item_to_message(item: Any) -> dict[str, str] | None:
    if not isinstance(item, dict):
        return None
    role = item.get("role")
    if role not in ("user", "assistant"):
        return None
    content = item.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("input_text", "output_text", "text"):
                text = part.get("text")
                if text:
                    parts.append(str(text))
            elif isinstance(part, str):
                parts.append(part)
        content = "".join(parts)
    return {"role": str(role), "content": str(content or "")}


class AssistantService:
    def __init__(
        self,
        station: Any,
        *,
        provider: Provider | None = None,
        home: Path | None = None,
        enabled: bool = True,
        reason: str = "",
        max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
        max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS,
        confirmation_timeout_s: float = DEFAULT_CONFIRMATION_TIMEOUT_S,
        mode: str | None = None,
    ) -> None:
        self.station = station
        self.enabled = bool(enabled)
        self.reason = reason
        self._mode = mode
        if provider is None and self.enabled and not reason:
            provider = EchoProvider()
        self.provider: Provider | None = provider
        self._dir = (Path(home) if home is not None else home_dir()) / "assistant"
        self._db_path = self._dir / "sessions.db"
        self._sessions: dict[str, Any] = {}
        self._known: set[str] = set()
        self._active: set[str] = set()
        self._pending: dict[tuple[str, str], asyncio.Future[bool]] = {}
        self.max_history_messages = max(1, int(max_history_messages))
        self.max_history_chars = max(1, int(max_history_chars))
        self.confirmation_timeout_s = max(0.01, float(confirmation_timeout_s))

    # -- metadata / welcome ----------------------------------------------------

    def meta(self) -> dict[str, Any]:
        configured = bool(self.enabled and self.provider is not None)
        if configured and self.provider is not None:
            mode = self._mode or self.provider.name
        else:
            mode = self._mode or "disabled"
        return {
            "enabled": self.enabled,
            "configured": configured,
            "mode": mode,
            "model": self.provider.model if configured and self.provider is not None else None,
            "reason": "" if configured else (self.reason or ("not_enabled" if not self.enabled else "")),
        }

    def _device_bound(self) -> bool:
        snapshot = getattr(self.station, "snapshot", None)
        if not callable(snapshot):
            return False
        try:
            data = snapshot()
        except Exception:  # noqa: BLE001 - welcome must never fail the request
            return False
        platform = data.get("platform", {}) if isinstance(data, dict) else {}
        return bool(platform.get("device_id"))

    def _welcome(self) -> list[str]:
        if not self._device_bound():
            return ["你还没有绑定机器人哦，想体验更多好玩的，先绑定机器人试试吧～"]
        return ["今天想让我帮你的机械臂做点什么？", "直接告诉我就行。"]

    # -- persistence (Agents SDK SQLiteSession) --------------------------------

    def _validate_id(self, conversation_id: Any) -> str:
        if not isinstance(conversation_id, str) or not CONVERSATION_ID_RE.match(conversation_id):
            raise InvalidRequest("invalid conversation_id")
        return conversation_id

    def _session_exists(self, conversation_id: str) -> bool:
        if conversation_id in self._known:
            return True
        if not self._db_path.is_file():
            return False
        try:
            conn = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
        except sqlite3.Error:
            return False
        try:
            row = conn.execute(
                "SELECT 1 FROM agent_sessions WHERE session_id = ?", (conversation_id,)
            ).fetchone()
            return row is not None
        except sqlite3.Error:
            return False
        finally:
            conn.close()

    def _session(self, conversation_id: str) -> Any:
        session = self._sessions.get(conversation_id)
        if session is not None:
            return session
        try:
            from agents import SQLiteSession
        except ImportError as exc:  # pragma: no cover - optional extra
            raise AssistantUnavailable(
                "openai-agents package is not installed; install litearm-station[assistant]"
            ) from exc
        self._dir.mkdir(parents=True, exist_ok=True)
        session = SQLiteSession(session_id=conversation_id, db_path=self._db_path)
        self._sessions[conversation_id] = session
        return session

    @staticmethod
    def _trim_messages(messages: list[dict[str, str]], max_messages: int, max_chars: int) -> list[dict[str, str]]:
        selected = messages[-max_messages:]
        kept: list[dict[str, str]] = []
        total = 0
        for message in reversed(selected):
            length = len(message.get("content", ""))
            if kept and total + length > max_chars:
                break
            kept.append(message)
            total += length
        kept.reverse()
        return kept

    # -- public API ------------------------------------------------------------

    def new_conversation(self) -> dict[str, Any]:
        conversation_id = uuid.uuid4().hex
        self._known.add(conversation_id)
        return {"conversation_id": conversation_id, "welcome": self._welcome()}

    async def get_session(self, conversation_id: str) -> dict[str, Any]:
        cid = self._validate_id(conversation_id)
        if not self._session_exists(cid):
            raise ConversationNotFound(f"unknown conversation: {cid}")
        session = self._session(cid)
        items = await session.get_items()
        messages = [message for item in items if (message := _item_to_message(item))]
        return {"conversation_id": cid, "messages": messages, "welcome": self._welcome()}

    async def begin_turn(self, conversation_id: str, message: str) -> Turn:
        """Validate, reserve the conversation and persist the user message."""
        if not self.enabled or self.provider is None:
            raise AssistantUnavailable(self.reason or "assistant is not configured")
        text = message.strip() if isinstance(message, str) else ""
        if not text:
            raise InvalidRequest("message must not be empty")
        if len(text) > MAX_MESSAGE_CHARS:
            raise InvalidRequest(f"message exceeds {MAX_MESSAGE_CHARS} characters")
        cid = self._validate_id(conversation_id)
        if not self._session_exists(cid):
            raise ConversationNotFound(f"unknown conversation: {cid}")
        if cid in self._active:
            raise ConversationBusy(f"conversation {cid} is already streaming")
        self._active.add(cid)
        try:
            session = self._session(cid)
            await session.add_items([{"role": "user", "content": text}])
        except BaseException:
            self._active.discard(cid)
            raise
        return Turn(conversation_id=cid, user_message=text)

    async def stream_turn(self, turn: Turn) -> AsyncIterator[dict[str, Any]]:
        """Stream provider events for a reserved turn, persisting the reply."""
        cid = turn.conversation_id
        session = self._session(cid)
        chunks: list[str] = []
        assistant_saved = False
        try:
            items = await session.get_items()
            history = [message for item in items if (message := _item_to_message(item))]
            history = self._trim_messages(history, self.max_history_messages, self.max_history_chars)

            async def request_confirmation(call_id: str) -> bool:
                return await self.request_confirmation(cid, call_id)

            turn_ctx = TurnContext(conversation_id=cid, request_confirmation=request_confirmation)
            provider = self.provider
            assert provider is not None  # begin_turn guarantees a provider
            try:
                async for event in provider.stream(history, tools=None, turn=turn_ctx):
                    if event.get("event") == events.EVENT_DELTA:
                        chunks.append(str(event.get("data", {}).get("text", "")))
                    yield event
            except asyncio.CancelledError:
                raise
            except ProviderError as exc:
                yield events.error(exc.code, str(exc))
                return
            except Exception as exc:  # noqa: BLE001 - surface provider failures as events
                yield events.error("provider_error", str(exc) or exc.__class__.__name__)
                return
            content = "".join(chunks)
            if content:
                await session.add_items([{"role": "assistant", "content": content}])
                assistant_saved = True
            yield events.done(content)
        finally:
            if not assistant_saved and chunks:
                partial = "".join(chunks)
                if partial:
                    try:
                        await session.add_items([{"role": "assistant", "content": partial}])
                    except BaseException:  # noqa: BLE001 - best-effort persistence on cancel/close
                        pass
            self._release_confirmations(cid)
            self._active.discard(cid)

    def is_active(self, conversation_id: str) -> bool:
        return conversation_id in self._active

    # -- tool confirmation gate -------------------------------------------------

    async def request_confirmation(self, conversation_id: str, call_id: str, *, timeout_s: float | None = None) -> bool:
        timeout = self.confirmation_timeout_s if timeout_s is None else float(timeout_s)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        key = (conversation_id, call_id)
        self._pending[key] = future
        try:
            return bool(await asyncio.wait_for(future, timeout=timeout))
        except asyncio.TimeoutError:
            return False
        finally:
            self._pending.pop(key, None)

    def _release_confirmations(self, conversation_id: str) -> None:
        for key in [key for key in self._pending if key[0] == conversation_id]:
            future = self._pending.pop(key, None)
            if future is not None and not future.done():
                future.cancel()

    def confirm(self, conversation_id: str, call_id: str, approved: bool) -> dict[str, Any]:
        """Approve or reject a pending tool call (called on the event loop)."""
        cid = self._validate_id(conversation_id)
        if not self._session_exists(cid):
            raise ConversationNotFound(f"unknown conversation: {cid}")
        if not isinstance(call_id, str) or not call_id:
            raise InvalidRequest("call_id must not be empty")
        future = self._pending.get((cid, call_id))
        if future is None or future.done():
            return {
                "ok": False,
                "code": "no_pending_confirmation",
                "message": "no pending tool confirmation",
                "conversation_id": cid,
                "call_id": call_id,
                "approved": bool(approved),
            }
        future.set_result(bool(approved))
        return {"ok": True, "conversation_id": cid, "call_id": call_id, "approved": bool(approved)}

    async def aclose(self) -> None:
        for session in self._sessions.values():
            close = getattr(session, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        self._sessions.clear()
        provider = self.provider
        close_provider = getattr(provider, "aclose", None)
        if callable(close_provider):
            try:
                await close_provider()
            except Exception:  # noqa: BLE001
                pass


def create_assistant_service(station: Any, *, home: Path | None = None) -> AssistantService:
    """Build the service from ``station.cfg.assistant`` and ``station.creds``."""
    cfg = getattr(station, "cfg", None)
    acfg = getattr(cfg, "assistant", None)
    creds = getattr(station, "creds", None)
    if acfg is None or not getattr(acfg, "enabled", False):
        return AssistantService(station, provider=None, home=home, enabled=False, reason="disabled")
    endpoint = resolve_endpoint(cfg, creds)
    if endpoint.reason:
        return AssistantService(
            station,
            provider=None,
            home=home,
            enabled=True,
            reason=endpoint.reason,
            mode=endpoint.mode or None,
        )
    try:
        from .agent import AgentProvider

        provider: Provider = AgentProvider(
            station=station,
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            model=acfg.model,
            max_steps=acfg.max_steps,
            timeout_s=acfg.timeout_s,
            temperature=acfg.temperature,
        )
    except Exception as exc:  # noqa: BLE001 - degrade to disabled instead of breaking the daemon
        return AssistantService(
            station,
            provider=None,
            home=home,
            enabled=True,
            reason=f"provider_init_failed: {exc}",
            mode=endpoint.mode or None,
        )
    return AssistantService(
        station,
        provider=provider,
        home=home,
        enabled=True,
        max_history_messages=acfg.max_history_messages,
        max_history_chars=acfg.max_history_chars,
        mode=endpoint.mode or None,
    )
