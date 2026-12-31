"""Model provider interface and OpenAI-compatible chat provider.

The service only depends on the ``Provider`` protocol.  Phase 2 ships
``ChatProvider`` (OpenAI ``chat.completions`` streaming, no tools); phase 3 adds
``AgentProvider`` in ``agent.py`` (OpenAI Agents SDK + tool calls).  Both use the
same OpenAI-compatible endpoint configured under ``assistant:`` in
``station.yaml``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol, runtime_checkable

from . import events

Message = dict[str, Any]
ProviderEvent = dict[str, Any]

CHAT_SYSTEM_PROMPT = "你是 LiteArm 机械臂助手的简短中文助手，目前只能回答问题，不能控制设备。"


class ProviderError(Exception):
    """Provider failure mapped to an ``error`` SSE event code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class TurnContext:
    """Per-turn hooks passed to providers that execute tools."""

    conversation_id: str
    request_confirmation: Callable[[str], Awaitable[bool]] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def map_provider_error(exc: BaseException) -> ProviderError:
    """Map SDK/network exceptions to the stable SSE error codes.

    HTTP status codes from the OpenAI SDK are checked first so platform gateway refusals
    (401/403 auth, 402 quota, 429 rate limit, 5xx unavailable) get readable Chinese hints.
    """
    if isinstance(exc, ProviderError):
        return exc
    name = exc.__class__.__name__
    message = str(exc) or name
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status in (401, 403):
            return ProviderError("provider_auth", "平台鉴权失败，请重新登录或更新设备凭据")
        if status == 402:
            return ProviderError("quota_exceeded", "平台额度不足，请联系管理员充值")
        if status == 429:
            return ProviderError("rate_limited", "请求过于频繁，请稍后重试")
        if status == 504:
            return ProviderError("provider_timeout", "模型请求超时，请稍后重试")
        if status >= 500:
            return ProviderError("provider_unavailable", "模型服务暂时不可用，请稍后重试")
        if status == 400:
            return ProviderError("provider_error", message)
    lowered = f"{name} {message}".lower()
    if "timeout" in lowered or isinstance(exc, TimeoutError):
        return ProviderError("provider_timeout", "模型请求超时，请稍后重试")
    if (
        "authentication" in lowered
        or "permissiondenied" in lowered
        or "unauthorized" in lowered
        or "invalid api key" in lowered
        or "incorrect api key" in lowered
    ):
        return ProviderError("provider_auth", "平台鉴权失败，请重新登录或更新设备凭据")
    if "connection" in lowered or "connect" in lowered or "unavailable" in lowered:
        return ProviderError("provider_unavailable", "模型服务暂时不可用，请稍后重试")
    return ProviderError("provider_error", message)


@runtime_checkable
class Provider(Protocol):
    """Streams assistant events for a conversation snapshot."""

    name: str
    model: str | None

    def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        turn: TurnContext | None = None,
    ) -> AsyncIterator[ProviderEvent]: ...


def create_openai_client(openai_module: Any, **kwargs: Any) -> Any:
    """Create an ``AsyncOpenAI`` client, tolerating broken proxy env vars.

    httpx raises ``ValueError`` at client construction when e.g. ``ALL_PROXY`` names an
    unsupported scheme; fall back to a client that ignores environment proxies so the
    daemon still starts and reports provider errors instead of failing to boot.
    """
    http_client = kwargs.pop("http_client", None)
    if http_client is not None:
        return openai_module.AsyncOpenAI(http_client=http_client, **kwargs)
    try:
        return openai_module.AsyncOpenAI(**kwargs)
    except ValueError:
        return openai_module.AsyncOpenAI(
            http_client=openai_module.DefaultAsyncHttpxClient(trust_env=False), **kwargs
        )


class EchoProvider:
    """Placeholder provider used by tests and offline smoke runs."""

    name = "echo"
    model: str | None = None

    def __init__(self, *, chunk_size: int = 4, delay_s: float = 0.0) -> None:
        self.chunk_size = max(1, int(chunk_size))
        self.delay_s = max(0.0, float(delay_s))

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        turn: TurnContext | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        user_text = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user_text = str(message.get("content", ""))
                break
        reply = f"（占位回复）已收到：{user_text}"
        for start in range(0, len(reply), self.chunk_size):
            yield events.delta(reply[start : start + self.chunk_size])
            if self.delay_s:
                await asyncio.sleep(self.delay_s)


class ChatProvider:
    """OpenAI-compatible streaming chat provider (no tool calls)."""

    name = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str = CHAT_SYSTEM_PROMPT,
        temperature: float = 0.2,
        timeout_s: float = 60.0,
        http_client: Any | None = None,
    ) -> None:
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ProviderError(
                "dependency_missing",
                "openai package is not installed; install litearm-station[assistant]",
            ) from exc
        self.model: str | None = model
        self.system_prompt = system_prompt
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        kwargs: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key,
            "timeout": self.timeout_s,
            "max_retries": 0,
        }
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = create_openai_client(openai, **kwargs)

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        turn: TurnContext | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        payload: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        for message in messages:
            role = message.get("role")
            if role not in ("user", "assistant"):
                continue
            payload.append({"role": role, "content": str(message.get("content", ""))})
        try:
            stream = await self._client.chat.completions.create(
                model=str(self.model),
                messages=payload,  # type: ignore[arg-type]
                stream=True,
                temperature=self.temperature,
            )
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None) if delta is not None else None
                if text:
                    yield events.delta(str(text))
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - mapped to stable error codes
            raise map_provider_error(exc) from exc

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            try:
                await close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
