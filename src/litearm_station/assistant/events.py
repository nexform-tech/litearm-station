"""SSE event names and payload builders shared by providers, service and API.

The wire format is frozen in phase 1 and only extended, never renamed, by later
phases.
"""

from __future__ import annotations

from typing import Any

EVENT_DELTA = "delta"
EVENT_TOOL_CALL = "tool_call"
EVENT_TOOL_RESULT = "tool_result"
EVENT_CONFIRM_REQUIRED = "confirm_required"
EVENT_DONE = "done"
EVENT_ERROR = "error"

EVENT_TYPES = frozenset(
    {
        EVENT_DELTA,
        EVENT_TOOL_CALL,
        EVENT_TOOL_RESULT,
        EVENT_CONFIRM_REQUIRED,
        EVENT_DONE,
        EVENT_ERROR,
    }
)


def delta(text: str) -> dict[str, Any]:
    return {"event": EVENT_DELTA, "data": {"text": text}}


def tool_call(call_id: str, name: str, args: dict[str, Any], risk: str = "safe") -> dict[str, Any]:
    return {"event": EVENT_TOOL_CALL, "data": {"call_id": call_id, "name": name, "args": args, "risk": risk}}


def tool_result(call_id: str, ok: bool, summary: str = "") -> dict[str, Any]:
    return {"event": EVENT_TOOL_RESULT, "data": {"call_id": call_id, "ok": ok, "summary": summary}}


def confirm_required(call_id: str, name: str, args: dict[str, Any], description: str = "") -> dict[str, Any]:
    return {
        "event": EVENT_CONFIRM_REQUIRED,
        "data": {"call_id": call_id, "name": name, "args": args, "description": description},
    }


def done(content: str, role: str = "assistant") -> dict[str, Any]:
    return {"event": EVENT_DONE, "data": {"message": {"role": role, "content": content}}}


def error(code: str, message: str) -> dict[str, Any]:
    return {"event": EVENT_ERROR, "data": {"code": code, "message": message}}
