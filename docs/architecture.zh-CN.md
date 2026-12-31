[English](architecture.md) | 简体中文

本文档面向开发者和集成人员，描述 LiteArm Station 的架构。

# 架构

## 背景

LiteArm Station 是 LiteArm 机械臂的客户端上位机，提供 `litearm` 命令行、本地
GUI daemon、设备注册、心跳与租约管理，并通过官方 `dreamlabs-client` → `inference/`
兼容链路执行策略。它不包含模型权重，也不包含任务级插件。

## 组件

| 组件 | 职责 | 依赖 |
|---|---|---|
| `src/litearm_station` | CLI、GUI daemon、配置、策略客户端、控制循环、驱动与相机注册表 | NumPy、PyYAML、可选 FastAPI/dreamlabs-client |
| `packages/litearm-driver-litearm` | LiteArm 真机驱动与 URDF 几何资产 | 核心、LiteArm SDK |
| `packages/litearm-driver-so101` | SO-101 驱动 | 核心 |
| `packages/litearm-driver-litearm-mujoco` | 仅本地保留的 MuJoCo 仿真驱动、相机与资产（不提交） | 核心、真机驱动、MuJoCo |
| `sdk/litearm-python`、`sdk/litegrip-python` | 通过 `make sdk` 安装的钉住版本 SDK submodule | git submodule |
| `src/litearm_station/assistant` | 对话模块后端：SSE 流式输出、SQLiteSession 会话存储（`~/.litearm/assistant/`）、OpenAI 兼容聊天 Provider 与基于 Agents SDK 的工具调用 harness（get_status/estop/stop 直接执行；start/home/reset/move_joint/move_pose 需确认；move_pose 的本地 IK 由驱动可选能力 `pose_ik_solver()` 提供） | 核心、`sse-starlette`（GUI extra）、`openai` + `openai-agents`（assistant extra） |
| `ui` | 打包进 `ui_dist.zip` 的 React 前端（主控台页：对话模块位于主控台上方，相机画面在对话模块内） | Node.js、pnpm |

## 数据流

1. 操作员配置 `~/.litearm/station.yaml` 与凭据。
2. `litearm robot up` 获取平台租约、启动心跳，并通过静态驱动注册表打开配置的硬件驱动。
3. 执行器观测、本地 state part 与已注册相机的画面被发送到策略端点；返回的关节目标经
   安全控制器校验后写入驱动。
4. 相机画面与状态可选地通过 Live View 推流。
5. GUI 对话模块访问回环 daemon 的 `/api/assistant/*`：每轮对话以 SSE 事件（`delta`、
   `tool_call`、`tool_result`、`confirm_required`、`done`、`error`）流式返回，Provider 可替换；
   阶段一使用占位 EchoProvider。

## 边界

- 核心代码保持通用；硬件相关行为位于 `packages/` 驱动包中，由静态注册表引用。
- 模型权重与模型配置位于 `model-online/bundles/`，不进入本仓库。
- MuJoCo 仿真驱动包仅保留在本地开发机，已被 git 忽略。

## 决策

- 驱动通过静态注册表（`DRIVER_PLUGIN_REGISTRY`、`CAMERA_PLUGIN_REGISTRY`）解析，
  不使用 entry point，与 `litearm-studio` 的直接 import 风格一致。
- SDK 以 git submodule 形式钉在 `sdk/` 下，由 `make sdk` 统一安装。
- 硬件驱动包与核心同仓，但保持独立可分发的包，避免真机部署被迫安装 MuJoCo。

## 客户端 VLA 适配层

协议保持 DreamLabs 不变，可选客户端适配层包括：控制循环每 tick 向 DreamClient `Window` 喂帧
（`obs_window`/`obs_fps`）；单 worker 线程复用 `Pacer`（`refill_due`/`mode`/`commanded`）异步预取，`ChunkPlayer`
按安装偏移跳过已消耗行；`ActionTransform` 处理 part 映射与动作语义；`EefToJointMap`/`EefStateProvider` 通过驱动
`pose_ik_solver()` 完成本地 FK/IK；`perception.StateProvider` 插件提供任务状态；`policy.postprocess` 按模型默认 <
`station.yaml` < 设备标定档分层合并。网络推理不持命令锁，急停仍走无锁路径并使在途/缓存回复失效。
