"""Tool registry wrapping ``StationService`` for the assistant agent.

Every tool emits ``tool_call`` / ``tool_result`` events and motion tools additionally
emit ``confirm_required`` and wait for the user's decision from
``/api/assistant/confirm``.  Tools never accept free-form robot commands: only the
fixed station actions (start/stop/home/reset/estop) plus point-to-point
``move_joint`` / ``move_pose`` are available.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Awaitable, Callable, Mapping

from . import events

EmitFn = Callable[[dict[str, Any]], None]
ConfirmFn = Callable[[str], Awaitable[bool]]

SAFE_ACTIONS = ("estop", "stop")
CONFIRM_ACTIONS = ("start", "home", "reset", "move_joint", "move_pose")

ACTION_DESCRIPTIONS = {
    "start": "确认启动机械臂（开始执行策略）？",
    "home": "确认让机械臂回零到 home 姿态？",
    "reset": "确认复位控制器？",
}


def _call_id() -> str:
    return uuid.uuid4().hex[:16]


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


def _joints_description(joints: Any) -> str:
    if isinstance(joints, Mapping):
        if not joints:
            return "{}"
        return "{" + ", ".join(f"{k}={_fmt(v)}" for k, v in joints.items()) + "}"
    if isinstance(joints, (list, tuple)):
        return "[" + ", ".join(_fmt(v) for v in joints) + "]"
    return str(joints)


def _move_joint_description(joints: Any, speed: float | None) -> str:
    text = f"确认让机械臂移动到关节目标 {_joints_description(joints)} rad"
    if speed is not None:
        text += f"（速度 {_fmt(speed)} rad/s）"
    return text + "？"


def _move_pose_description(args: Mapping[str, Any]) -> str:
    pos = f"x={_fmt(args.get('x'))}, y={_fmt(args.get('y'))}, z={_fmt(args.get('z'))}"
    if all(args.get(k) is not None for k in ("roll", "pitch", "yaw")):
        ori = (
            f"姿态 rpy=({_fmt(args.get('roll'))}, {_fmt(args.get('pitch'))}, "
            f"{_fmt(args.get('yaw'))})"
        )
    else:
        ori = "保持当前姿态"
    extras: list[str] = []
    if args.get("frame"):
        extras.append(f"frame={args.get('frame')}")
    if args.get("speed") is not None:
        extras.append(f"速度 {_fmt(args.get('speed'))} rad/s")
    suffix = ("，" + "，".join(extras)) if extras else ""
    return f"确认将机械臂末端移动到 {pos}（{ori}{suffix}）？"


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


def _motion_summary(station: Any) -> dict[str, Any]:
    info_fn = getattr(station, "motion_info", None)
    if not callable(info_fn):
        return {}
    try:
        data = info_fn()
    except Exception:  # noqa: BLE001 - status must never break the tool
        return {}
    return dict(data) if isinstance(data, Mapping) else {}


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

    async def run_confirmed_action(
        action: str,
        args: Mapping[str, Any] | None = None,
        *,
        description: str | None = None,
        executor: Callable[[], Any] | None = None,
    ) -> str:
        call_id = _call_id()
        call_args = {"action": action} if args is None else dict(args)
        emit(events.tool_call(call_id, action, call_args, risk="confirm"))
        summary = _snapshot_summary(station)
        if summary.get("dry_run"):
            message = "当前为 dry-run 只读模式，未执行运动"
            emit(events.tool_result(call_id, False, message))
            return json.dumps({"ok": False, "action": action, "message": message}, ensure_ascii=False)
        emit(
            events.confirm_required(
                call_id,
                action,
                call_args,
                description=description
                or ACTION_DESCRIPTIONS.get(action, f"确认执行 {action}？"),
            )
        )
        approved = await request_confirmation(call_id)
        if not approved:
            message = "用户已取消，未执行"
            emit(events.tool_result(call_id, False, message))
            return json.dumps({"ok": False, "action": action, "message": message}, ensure_ascii=False)
        try:
            if executor is not None:
                result = await asyncio.to_thread(executor)
            else:
                result = await asyncio.to_thread(station.command, action)
        except Exception as exc:  # noqa: BLE001 - returned to the model as tool output
            message = str(exc) or exc.__class__.__name__
            emit(events.tool_result(call_id, False, message))
            return json.dumps({"ok": False, "action": action, "message": message}, ensure_ascii=False)
        ok, text = _result_summary(result, action)
        emit(events.tool_result(call_id, ok, text))
        payload = result if isinstance(result, dict) else {"ok": ok, "message": text}
        return json.dumps(payload, ensure_ascii=False)

    async def reject_tool(action: str, args: Mapping[str, Any], message: str) -> str:
        call_id = _call_id()
        emit(events.tool_call(call_id, action, dict(args), risk="confirm"))
        emit(events.tool_result(call_id, False, message))
        return json.dumps({"ok": False, "action": action, "message": message}, ensure_ascii=False)

    @function_tool(name_override="get_status", strict_mode=False)
    async def get_status() -> str:
        """查询机械臂当前状态：状态机、驱动、平台在线、dry-run、原因与故障；
        以及运动能力：joint_names（关节顺序与名称）、q（当前关节角，rad）、
        joint_limits（每个关节的 [下限, 上限]，rad）、speed_limit（最大速度 rad/s）、
        pose_ik_available、pose_frames、end_effector（当前末端位姿 [x,y,z,roll,pitch,yaw]，米/弧度）、
        can_move_joint / can_move_pose。"""
        call_id = _call_id()
        emit(events.tool_call(call_id, "get_status", {}, risk="safe"))
        summary = await asyncio.to_thread(_snapshot_summary, station)
        motion = await asyncio.to_thread(_motion_summary, station)
        if motion:
            summary.update(motion)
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
        """请求启动机械臂执行 VLA 策略模型（开始推理控制）；需要用户在前端确认后才会真正执行。
        仅做点位运动（move_joint / move_pose）时不需要 start，也不使用推理模型。"""
        return await run_confirmed_action("start")

    @function_tool(name_override="home", strict_mode=False)
    async def home() -> str:
        """请求让机械臂回零到 home 姿态；需要用户在前端确认后才会真正执行。"""
        return await run_confirmed_action("home")

    @function_tool(name_override="reset", strict_mode=False)
    async def reset() -> str:
        """请求复位控制器；需要用户在前端确认后才会真正执行。"""
        return await run_confirmed_action("reset")

    @function_tool(name_override="move_joint", strict_mode=False)
    async def move_joint(
        joints: list[float] | dict[str, float],
        speed: float | None = None,
    ) -> str:
        """关节空间点位运动：把机械臂移动到指定的绝对关节角目标（单位弧度，不是增量）。
        joints 可以是完整关节角列表（长度和顺序与 get_status 返回的 joint_names 一致，
        例如 [j0, j1, ...]），也可以是 {关节名: 弧度} 映射（例如 {"joint1": 0.2, "joint4": -0.1}，
        只改指定关节，其余关节保持当前目标）。夹爪等其他执行器保持不变。
        speed 可选，单位 rad/s，省略用默认速度，不能超过 get_status 返回的 speed_limit。
        调用前先 get_status 获取 joint_names / joint_limits / q；目标必须落在关节限位内。
        这是真实机械臂运动，必须经用户在前端确认后才会执行；不检测工作台/人员/外部障碍。"""
        args: dict[str, Any] = {"joints": joints}
        if speed is not None:
            args["speed"] = speed

        def execute() -> Any:
            return station.move_joint(**args)

        return await run_confirmed_action(
            "move_joint",
            args,
            description=_move_joint_description(joints, speed),
            executor=execute,
        )

    @function_tool(name_override="move_pose", strict_mode=False)
    async def move_pose(
        x: float,
        y: float,
        z: float,
        roll: float | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
        frame: str | None = None,
        speed: float | None = None,
    ) -> str:
        """笛卡尔点位运动：把机械臂末端（工具/法兰）移动到指定位姿，先本地 IK 求关节角再执行。
        x, y, z 单位米，在基座（URDF root）坐标系；roll, pitch, yaw 单位弧度，
        三者同时给出时遵循 SDK 的 extrinsic XYZ rpy 约定；三者全部省略则保持当前姿态。
        不支持只给部分姿态。frame 可选 "tool" 或 "flange"，省略使用驱动默认帧；
        speed 可选（rad/s），省略用默认速度，上限见 get_status 的 speed_limit。
        调用前先 get_status 获取当前末端位姿（end_effector）与可用帧（pose_frames）。
        本地 IK 只检查关节限位、奇异点与机械臂自碰，不检测工作台/人员/外部障碍；
        这是真实机械臂运动，必须经用户在前端确认后才会执行。"""
        if any(v is not None for v in (roll, pitch, yaw)) and not all(
            v is not None for v in (roll, pitch, yaw)
        ):
            args = {"x": x, "y": y, "z": z}
            for key, value in (("roll", roll), ("pitch", pitch), ("yaw", yaw)):
                if value is not None:
                    args[key] = value
            if frame is not None:
                args["frame"] = frame
            if speed is not None:
                args["speed"] = speed
            return await reject_tool(
                "move_pose",
                args,
                "roll、pitch、yaw 必须同时提供，或全部省略以保持当前姿态",
            )
        args: dict[str, Any] = {"x": x, "y": y, "z": z}
        for key, value in (("roll", roll), ("pitch", pitch), ("yaw", yaw)):
            if value is not None:
                args[key] = value
        if frame is not None:
            args["frame"] = frame
        if speed is not None:
            args["speed"] = speed
        pose = {k: args[k] for k in ("x", "y", "z", "roll", "pitch", "yaw") if k in args}

        def execute() -> Any:
            return station.move_pose(pose, frame=frame, speed=speed)

        return await run_confirmed_action(
            "move_pose",
            args,
            description=_move_pose_description(args),
            executor=execute,
        )

    return [get_status, estop, stop, start, home, reset, move_joint, move_pose]
