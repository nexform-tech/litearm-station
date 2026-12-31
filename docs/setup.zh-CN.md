[English](setup.md) | 简体中文

本指南面向开发者和运维人员，说明如何安装并验证 LiteArm Station。

# 安装

## 前置条件

- Python 3.10 或更高版本。
- 支持 submodule 的 git。
- 仅开发 `ui/` 前端时需要 Node.js 20 和 pnpm。

## 1. 安装依赖

```bash
cd litearm-station
git submodule update --init --recursive
python3 -m pip install -e ".[test,gui]"
make sdk PY=python3
```

GUI 对话模块默认经平台网关调用模型，依赖可选的 assistant SDK（`openai`、`openai-agents`、
`sse-starlette`）；发布包已离线内置，源码环境需要时执行：

```bash
python3 -m pip install -e ".[assistant]"
```

完成 `litearm auth login` 与 `litearm setup` 后，对话模块自动从现有凭据派生 `{gateway_url}/v1/assistant`，
并使用设备 token 鉴权；Station 不保存厂商 API Key。本地直连厂商调试需显式配置 `assistant.base_url` 与
`assistant.allow_direct: true` 后使用 `LITEARM_ASSISTANT_API_KEY`。

按需安装硬件驱动包：

```bash
python3 -m pip install -e "packages/litearm-driver-litearm[real]"   # LiteArm 真机
python3 -m pip install -e packages/litearm-driver-so101             # SO-101
```

## 2. 构建

Python 包为纯 Python，不需要单独构建。UI 构建产物已打包在
`src/litearm_station/ui_dist.zip`；修改前端后运行：

```bash
cd ui && pnpm install && pnpm build
```

## 3. 验证

```bash
make gates
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -q tests
litearm --help >/dev/null
```

预期结果：交付门禁通过，核心测试全部通过，CLI 正常输出版本帮助信息。

## 绑定设备与更换平台 API 密钥

设备绑定只在客户端显式执行（`litearm setup` 或 GUI 设备页按钮），客户端启动/重启只做租约和心跳，不会重新注册设备：

1. 在平台网页创建带 `devices:write` 权限的 API Key（仅用于注册/换绑/轮换设备凭据）。
2. 执行 `litearm auth login --api-key ... --api-url ...` 保存凭据。
3. 执行 `litearm setup --serial <稳定序列号> --name ...`，或在 GUI 设备页点击“保存并绑定 / 更新绑定信息”。
4. 首次绑定/接管设备时，注册响应一次性返回 `device_token`（`lta_dev_...`，含
   `devices:read/write`、`models:read`、`inference:invoke`、`live:connect`）。运行期心跳、租约、
   推理 `/v1/get_action`、`/v1/models` 与 Live View 使用该设备凭据：执行
   `litearm auth login --api-key <device_token> --api-url ...` 保存。
   兼容旧版没有 `device_token` 的部署时，同一把平台 Key 必须同时具备
   `devices:write` + `models:read` + `inference:invoke` + `live:connect`。

- serial 是设备在租户内的唯一标识，真机请使用稳定的硬件序列号；更改 serial 会被平台当作新设备。
- 重复绑定只更新设备快照（名称、型号、固件/SDK 版本、能力）并保持设备 ID 与首次绑定时间不变。
- 更换平台 API Key：绑定密钥之间不能静默换绑（其他同租户 Key 重新注册同一 serial 会被平台 409
  `device_already_bound` 拒绝并写入审计）。请使用当前绑定 Key 或平台管理员调用
  `POST /api/v1/devices/{id}/credentials/rotate` 轮换设备凭据（旧 `lta_dev_` token 立即吊销，平台
  inference 缓存 TTL 为 5s），或 `DELETE /api/v1/devices/{id}/credentials` 解绑后再用新 Key 注册。
  同一绑定 Key 重复注册只更新设备快照并保持设备 ID 与首次绑定时间不变。
- 客户端注册不发送随机 `Idempotency-Key`，依赖平台按租户 + serial 的幂等 upsert；避免更换 Key 后命中旧请求缓存而跳过密钥更新。
- GUI 列表中的“设为当前控制设备”（`/api/devices/bind`）只写本地 `station.yaml` 并重启服务，不会在平台创建或修改绑定。

## 故障排查

**提示需要 `Python 3.10+`**

升级解释器，或在运行 `make` 时通过 `PY` 指定较新的 Python。

**`unknown driver plugin 'litearm'`**

从 `packages/` 安装对应驱动包，并用 `litearm doctor --plugins` 确认。

**`LiteArm SDK (litearm) is not installed`**

在仓库根目录运行 `make sdk` 安装钉住版本的 SDK submodule。


## 超时语义与安全停机

- `policy.retries` 默认 `0`，只作用于明确“未执行”的可重试拒绝（`pool_warming` / `rate_limited` /
  `queue_timeout` / `pool_full` 且 `retryable=true`）。
- `get_action` 超时或协议错误（结果未知）**绝不重试**：控制循环立即进入安全停机（`station.safe_stop`）
  并调用 `reset_episode()` 清理会话；恢复需显式重新 `start`/重启控制。避免重复执行动作与重复计费。

## 任务/感知状态插件（`ball_state` 等）

核心 `StateResolver` 只提供本体状态（`arm_q`、`arm_dq` 等）。任务相关观测（例如乒乓模型的
`ball_pos`/`ball_vel`，能力名 `ball_state`）由驱动或任务感知插件实现
`local_state_parts()` / `read_local_state_parts()` 提供；模型包 `manifest.json` 的
`required_capabilities` 声明缺失能力。preflight 缺少 part 时会列出能力和修复建议。开箱验证请用
`litearm-demo-core`（只依赖 `arm_q`/`arm_dq`）。


## 动作后处理与 last_action（Phase 2）

contract v2 模型包（如 `litearm-pingpong-v3-7750`）不再由 model-online 做机械臂后处理，请在
`station.yaml` 配置：

```yaml
policy:
  postprocess:
    window: {ready: [...], span: [...]}   # 模型归一化输出 [-1,1] -> 关节窗口
    ema_alpha: 0.3
    max_speed: 1.0
    level_offset: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 每台设备现场标定
```

执行顺序：模型侧 scale/clip → window → EMA → slew → 减 `level_offset` → 关节限位 → 写入驱动；
`last_action` 反馈为上一拍实际写入驱动的目标。`POSTPROCESS_IN_STATION=off` 可临时回退旧 v1 服务端
后处理链路。参数初值见模型包 `manifest.json` 的 `postprocess.station_postprocess`。


> 废弃说明：`policy.observation_schema` / `policy.action_schema` / `policy.embodiment_config`
> 作为契约回退字段已标记废弃（加载时输出 `DeprecationWarning`），将在下一个发布周期后移除；
> 运行期契约以平台 `GET /api/v1/models` 返回的 `embodiment_config` 为准，本地字段仅保留给离线测试 fixture。

## VLA 客户端适配

- 模型列表/预检：`litearm models list [--all] [--json]` 或 `GET /api/models`（30s 缓存，含兼容原因）；设备向导提供模型下拉。
- 后处理分层：模型默认 < `station.yaml policy.postprocess` < 设备标定档 `~/.litearm/calibrations/<device_id>.yaml`。
  `litearm policy postprocess show|import|set|calibrate|reset`（标定需 `--yes`，仅 `--apply` 写档）；HTTP
  `GET/POST /api/policy/postprocess`、`POST /api/policy/postprocess/calibrate`（`dry_preview=true` 仅预览）、
  `DELETE /api/policy/postprocess/calibration`；GUI 设置页提供面板。标定经正常 controller 管线（限位/slew/EMA），
  |offset| > min(0.2 rad, span/2) 或 stddev > 0.02 拒绝写入，急停中止且不写档。
- 观测窗口与异步预取：`policy.obs_window`（默认 9）/`policy.obs_fps`（默认 5）逐 tick 喂入 DreamClient Window；首块同步，
  后续块由 worker 线程复用 `refill_due()/mode/get_action(commanded=...)` 预取（`async_prefetch`: auto/on/off、
  `sync_above_ms`、`execution_horizon`、`action_hz`）；预取块安装时跳过 RTT 期间已消耗行（`ChunkPlayer.push start_offset`）。
  超时/协议错误仍 `result_unknown=True` 立即安全停机。
- 动作语义：`policy.action_transform` 支持 part 名映射（名称/kind/显式 actuator）、`scale/offset/clip`、
  `delta/velocity`、夹爪语义（`closed0_open1`/`normalized`/`raw`、`binarize`、`invert`）；无法映射时 preflight 拒绝。
- EEF：`policy.action_space: eef` + `policy.eef`（frame/rotation/absolute/tcp/ik）；客户端以驱动
  `pose_ik_solver()` 补 `state.*_eef_xyz/rot6` 并逐行 IK 解为关节块（与 `move_pose` 共用本地 IK，不引入 `dream_ik`）；
  `litearm calibrate tcp` 查看/设置/重置 TCP。
- Prompt 热更新：Live View 修改 prompt 调用运行中策略 `set_task`（`policy.prompt_hot_reload` 默认 true），
  模型声明 `prompt_immutable` 或关闭配置时保持 stop+Start。
- 感知插件：`perception.providers/config` + `StateProvider` 协议与静态注册表；`StationService.start()` 打开、
  shutdown 关闭；`required_capabilities` 在 preflight 对照插件能力，缺失时提示安装；打包用 `EXTRA_PLUGINS` 按需收集。
- `trained_inputs`：平台支持时对相机宽高比/prompt 偏差告警（不拒绝），接口不存在静默跳过；`doctor --model` 同样显示。
