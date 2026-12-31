"""Tool registry wrapping ``StationService`` for the assistant agent.

Every tool emits ``tool_call`` / ``tool_result`` events and motion tools additionally
emit ``confirm_required`` and wait for the user's decision from
``/api/assistant/confirm``.  Tools never accept free-form robot commands: only the
fixed station actions (start/stop/home/reset/estop) are available.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Awaitable, Callable

from . import events

EmitFn = Callable[[dict[str, Any]], None]
ConfirmFn = Callable[[str], Awaitable[bool]]

SAFE_ACTIONS = ("estop", "stop")
CONFIRM_ACTIONS = ("start", "home", "reset")

ACTION_DESCRIPTIONS = {
    "start": "确认启动机械臂（开始执行策略）？",
    "home": "确认让机械臂回零到 home 姿态？",
    "reset": "确认复位控制器？",
}


def _call_id() -> str:
    return uuid.uuid4().hex[:16]


def _snapshot_summary(station: Any) -> dict[str, Any]:
    snapshot = getattr(station, "snapshot", None)
    data = snapshot() if callable(snapshot) else {}
    if not isinstance(data, dict):
        data = {}
    st = data.get("station", {}) if isinstance(data.get("station"), dict) else {}
    platform = data.get("platform", {}) if isinstance(data.get("platform"), dict) else {}
    driver = st.get("driver", {}) if isinstance(st.get("driver"), dict) else {}
    return {
        "state": st.get("state"),
        "reason": st.get("reason", ""),
        "dry_run": bool(st.get("dry_run", False)),
        "driver": {
            "mode": driver.get("mode"),
            "name": driver.get("name"),
            "fault": driver.get("fault"),
        },
        "platform": {
            "online": bool(platform.get("online", False)),
            "device_id": platform.get("device_id", ""),
            "last_error": platform.get("last_error", ""),
        },
    }


def _result_summary(result: Any, fallback: str) -> tuple[bool, str]:
    if not isinstance(result, dict):
        return False, fallback
    ok = bool(result.get("ok", False))
    text = result.get("message") or result.get("state") or fallback
    return ok, str(text)


def build_tools(station: Any, *, emit: EmitFn, request_confirmation: ConfirmFn) -> list[Any]:
    """Build ``FunctionTool`` objects bound to one active turn."""
    try:
        from agents import function_tool
    except ImportError as exc:  # pragma: no cover - optional extra
        from .provider import ProviderError

        raise ProviderError(
            "dependency_missing",
            "openai-agents package is not installed; install litearm-station[assistant]",
        ) from exc

    async def run_safe_action(name: str) -> str:
        call_id = _call_id()
        emit(events.tool_call(call_id, name, {}, risk="safe"))
        try:
            result = await asyncio.to_thread(station.command, name)
        except Exception as exc:  # noqa: BLE001 - returned to the model as tool output
            message = str(exc) or exc.__class__.__name__
            emit(events.tool_result(call_id, False, message))
            return json.dumps({"ok": False, "action": name, "message": message}, ensure_ascii=False)
        ok, summary = _result_summary(result, name)
        emit(events.tool_result(call_id, ok, summary))
        payload = result if isinstance(result, dict) else {"ok": ok, "message": summary}
        return json.dumps(payload, ensure_ascii=False)

    async def run_confirmed_action(action: str) -> str:
        call_id = _call_id()
        args = {"action": action}
        emit(events.tool_call(call_id, action, args, risk="confirm"))
        summary = _snapshot_summary(station)
        if summary.get("dry_run"):
            message = "当前为 dry-run 只读模式，未执行运动"
            emit(events.tool_result(call_id, False, message))
            return json.dumps({"ok": False, "action": action, "message": message}, ensure_ascii=False)
        emit(
            events.confirm_required(
                call_id,
                action,
                args,
                description=ACTION_DESCRIPTIONS.get(action, f"确认执行 {action}？"),
            )
        )
        approved = await request_confirmation(call_id)
        if not approved:
            message = "用户已取消，未执行"
            emit(events.tool_result(call_id, False, message))
            return json.dumps({"ok": False, "action": action, "message": message}, ensure_ascii=False)
        try:
            result = await asyncio.to_thread(station.command, action)
        except Exception as exc:  # noqa: BLE001 - returned to the model as tool output
            message = str(exc) or exc.__class__.__name__
            emit(events.tool_result(call_id, False, message))
            return json.dumps({"ok": False, "action": action, "message": message}, ensure_ascii=False)
        ok, text = _result_summary(result, action)
        emit(events.tool_result(call_id, ok, text))
        payload = result if isinstance(result, dict) else {"ok": ok, "message": text}
        return json.dumps(payload, ensure_ascii=False)

    @function_tool(name_override="get_status", strict_mode=False)
    async def get_status() -> str:
        """查询机械臂当前状态：状态机、驱动、平台在线、dry-run、原因与故障。"""
        call_id = _call_id()
        emit(events.tool_call(call_id, "get_status", {}, risk="safe"))
        summary = await asyncio.to_thread(_snapshot_summary, station)
        emit(events.tool_result(call_id, True, f"state={summary.get('state')}"))
        return json.dumps(summary, ensure_ascii=False)

    @function_tool(name_override="estop", strict_mode=False)
    async def estop() -> str:
        """立即急停并进入安全态，无需用户确认。"""
        return await run_safe_action("estop")

    @function_tool(name_override="stop", strict_mode=False)
    async def stop() -> str:
        """停止当前策略执行，无需用户确认。"""
        return await run_safe_action("stop")

    @function_tool(name_override="start", strict_mode=False)
    async def start() -> str:
        """请求启动机械臂执行策略；需要用户在前端确认后才会真正执行。"""
        return await run_confirmed_action("start")

    @function_tool(name_override="home", strict_mode=False)
    async def home() -> str:
        """请求让机械臂回零到 home 姿态；需要用户在前端确认后才会真正执行。"""
        return await run_confirmed_action("home")

    @function_tool(name_override="reset", strict_mode=False)
    async def reset() -> str:
        """请求复位控制器；需要用户在前端确认后才会真正执行。"""
        return await run_confirmed_action("reset")

    return [get_status, estop, stop, start, home, reset]
