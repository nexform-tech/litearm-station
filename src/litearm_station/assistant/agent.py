"""Agents SDK harness provider: tool calling over a chat-completions endpoint.

Uses ``openai-agents`` (Agent / Runner.run_streamed / function_tool) with an
``OpenAIChatCompletionsModel`` so any OpenAI-compatible endpoint (DeepSeek, local
vLLM, ...) works.  SDK stream events are mapped onto the frozen SSE event
protocol from ``events.py``; tool execution events are emitted by ``tools.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any, AsyncIterator

from . import events
from .provider import Message, ProviderEvent, ProviderError, TurnContext, create_openai_client, map_provider_error

AGENT_INSTRUCTIONS = (
    "你是 LiteArm 机械臂的本地助手。"
    "你可以调用工具查询机械臂状态（get_status）、急停（estop）和停止（stop）；"
    "启动（start）、回零（home）、复位（reset）必须由用户在前端确认后才会执行。"
    "规则：用户意图不明确或描述模糊时，先调用 get_status 查看状态，再询问确认；"
    "不要编造不存在的动作或状态；工具返回失败或被用户拒绝时如实告知原因；"
    "回答简短清晰，使用简体中文。"
)


def _disable_default_trace_export() -> None:
    """Avoid the Agents SDK default trace exporter (no background network egress).

    ``set_tracing_disabled(True)`` still builds the default exporter, so install a
    processor-less provider when the application has not configured its own.
    """
    try:
        import agents.tracing.setup as tracing_setup
    except Exception:  # noqa: BLE001 - optional dependency
        return
    if tracing_setup.GLOBAL_TRACE_PROVIDER is not None:
        return
    from agents.tracing import set_trace_provider
    from agents.tracing.provider import DefaultTraceProvider

    set_trace_provider(DefaultTraceProvider())


class AgentProvider:
    """Tool-calling provider built on the OpenAI Agents SDK."""

    name = "agent"

    def __init__(
        self,
        *,
        station: Any,
        base_url: str,
        api_key: str,
        model: str,
        max_steps: int = 8,
        timeout_s: float = 60.0,
        temperature: float = 0.2,
        instructions: str = AGENT_INSTRUCTIONS,
        http_client: Any | None = None,
    ) -> None:
        try:
            import openai
            from agents import ModelSettings, OpenAIChatCompletionsModel, RunConfig
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ProviderError(
                "dependency_missing",
                "openai-agents package is not installed; install litearm-station[assistant]",
            ) from exc
        _disable_default_trace_export()
        self.station = station
        self.model: str | None = model
        self.max_steps = max(1, int(max_steps))
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.instructions = instructions
        self._model_settings = ModelSettings(temperature=self.temperature)
        self._run_config = RunConfig(tracing_disabled=True, workflow_name="litearm-assistant")
        kwargs: dict[str, Any] = {
            "base_url": base_url,
            "api_key": api_key,
            "timeout": self.timeout_s,
            "max_retries": 0,
        }
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._client = create_openai_client(openai, **kwargs)
        self._model = OpenAIChatCompletionsModel(model=model, openai_client=self._client)

    @staticmethod
    def _input_items(messages: list[Message]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role in ("user", "assistant"):
                items.append({"role": role, "content": str(message.get("content", ""))})
        return items

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        turn: TurnContext | None = None,
    ) -> AsyncIterator[ProviderEvent]:
        from agents import Agent, Runner
        from agents.stream_events import RawResponsesStreamEvent

        from .tools import build_tools

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(event: dict[str, Any]) -> None:
            # Tools may run on the event loop or in a worker thread; only wake the
            # queue safely when called from another thread.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            else:
                queue.put_nowait(event)

        async def request_confirmation(call_id: str) -> bool:
            if turn is None or turn.request_confirmation is None:
                return False
            return await turn.request_confirmation(call_id)

        agent = Agent(
            name="litearm_assistant",
            instructions=self.instructions,
            tools=build_tools(
                self.station,
                emit=emit,
                request_confirmation=request_confirmation,
            ),
            model=self._model,
            model_settings=self._model_settings,
        )
        result = Runner.run_streamed(
            agent,
            input=self._input_items(messages),
            max_turns=self.max_steps,
            run_config=self._run_config,
        )

        async def pump() -> None:
            try:
                async for event in result.stream_events():
                    if isinstance(event, RawResponsesStreamEvent):
                        data = event.data
                        if getattr(data, "type", "") == "response.output_text.delta":
                            text = getattr(data, "delta", "")
                            if text:
                                queue.put_nowait(events.delta(str(text)))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - mapped to stable error codes
                err = map_provider_error(exc)
                queue.put_nowait(events.error(err.code, str(err)))
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(pump())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            cancel = getattr(result, "cancel", None)
            if callable(cancel):
                with contextlib.suppress(Exception):
                    cancel()
            if not task.done():
                task.cancel()
            with contextlib.suppress(BaseException):
                await task

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                await close()
