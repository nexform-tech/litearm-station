[English](README.md) | 简体中文

LiteArm 客户端上位机：统一的命令行、本地 GUI daemon 与硬件驱动包仓库，用于注册设备、控制机械臂并执行平台下发的动作策略。

# litearm-station

## 安装

```bash
git submodule update --init --recursive
python3 -m pip install -e ".[test,gui]"
make sdk PY=python3
```

按需安装硬件驱动包：

```bash
python3 -m pip install -e "packages/litearm-driver-litearm[real]"
python3 -m pip install -e packages/litearm-driver-so101
```

## 用法

```bash
litearm auth login --api-key lta_... --api-url http://localhost:3000
litearm setup --serial LA4-A-001 --driver-mode fake --dry-run --yes
litearm robot up --autostart --duration-s 30
```

## 绑定设备与更换平台 API 密钥

设备绑定只在客户端显式执行（`litearm setup` 或 GUI 设备页按钮），客户端启动/重启只做租约和心跳，不会重新注册设备：

1. 在平台网页创建带 `devices:write` 权限的 API Key。
2. 执行 `litearm auth login --api-key ... --api-url ...` 保存凭据。
3. 执行 `litearm setup --serial <稳定序列号> --name ...`，或在 GUI 设备页点击“保存并绑定 / 更新绑定信息”。

- serial 是设备在租户内的唯一标识，真机请使用稳定的硬件序列号；更改 serial 会被平台当作新设备。
- 重复绑定只更新设备快照（名称、型号、固件/SDK 版本、能力）并保持设备 ID 与首次绑定时间不变。
- 更换平台 API Key：在平台创建新 Key → 客户端 `litearm auth login` 保存新 Key → 在 GUI 设备页点击“更新绑定信息 / 更换平台密钥”（或重新执行 `litearm setup` 同一 serial）。平台只更新当前绑定密钥，首次绑定时间不变。
- 客户端注册不发送随机 `Idempotency-Key`，依赖平台按租户 + serial 的幂等 upsert；避免更换 Key 后命中旧请求缓存而跳过密钥更新。
- GUI 列表中的“设为当前控制设备”（`/api/devices/bind`）只写本地 `station.yaml` 并重启服务，不会在平台创建或修改绑定。

## 对话模块（平台网关，默认开启）

对话模块默认启用并走平台网关：Station 不保存厂商 API Key，只使用平台设备凭据。
平台管理端在 `.env` 配置模型别名（如 `ASSISTANT_MODELS={"assistant-default":{"provider":"deepseek","model":"deepseek-chat"}}`），
并在「运营后台 → 推理接入」登记类型为 `openai` 的 Provider（`base_url` + 平台凭据填厂商 Key）。

Station 侧只需：

```bash
litearm auth login --api-key <平台 API Key> --api-url https://platform.example.com
litearm setup --serial <稳定序列号> --name ...   # 绑定并自动保存 device token
```

`~/.litearm/station.yaml` 默认已包含 `assistant.enabled: true`、`model: assistant-default`、
`gateway_path: /v1/assistant`，省略 `base_url` 时会从 `gateway_url`(缺省回退 `api_url`) 派生
`{gateway}/v1/assistant`，并用 `LITEARM_API_KEY` 设备 token 鉴权。若缺少配置则显示“未配置”，
不影响主控台/控制/设备绑定。

发布包（单文件二进制和离线 aarch64 包）已内置 `[assistant]` 依赖（`openai`、`openai-agents`、
`sse-starlette`），无需用户联网安装。

本地直连厂商调试（仅开发）：在 `station.yaml` 显式设置 `assistant.base_url` 与
`assistant.allow_direct: true`，并把厂商 Key 写入 `~/.litearm/credentials` 的
`LITEARM_ASSISTANT_API_KEY`；默认 `allow_direct: false` 不会读取该 Key。工具：`get_status` /
`estop` / `stop` 直接执行；`start` / `home` / `reset` / `move_joint` / `move_pose` 需前端确认；dry-run 下运动类工具不执行。
`move_joint` 为关节空间绝对弧度目标；`move_pose` 为末端笛卡尔位姿（米/弧度，基座系，SDK extrinsic XYZ rpy），
通过 LiteArm SDK 本地 IK（可选 extra `litearm-driver-litearm[ik]`，需要 Pinocchio）解算后交给站内控制器执行；
缺少 Pinocchio 时 `move_pose` 返回 `pose_ik_unavailable`，`move_joint` 不受影响。
会话保存于 `~/.litearm/assistant/sessions.db`。

## 文档

- [文档索引](docs/index.zh-CN.md)
- [安装与验证](docs/setup.zh-CN.md)
- [架构](docs/architecture.zh-CN.md)

## VLA 接入扩展

支持 `litearm models list`、`litearm policy postprocess show|import|set|calibrate|reset`、
`litearm calibrate tcp`，以及 `/api/models`、`/api/policy/postprocess`（含 `/calibrate` 与 `DELETE /calibration`）。
`station.yaml` 新增 `policy.obs_window/obs_fps/async_prefetch/sync_above_ms/action_space/eef/action_transform/
prompt_hot_reload` 与 `perception.providers/config`；EEF 走本地驱动 `pose_ik_solver()`，不引入 `dream_ik`。
详见 `docs/setup.md` 与 `docs/architecture.md`。
