# litearm-station（LiteArm 客户端上位机：单仓）

`litearm` 命令行与本地 GUI daemon：配置向导、设备注册、在线心跳、单控制者租约、
`robot run/up/down/log/report`，推理经官方 `dreamlabs-client` → `inference/` 兼容链路。
客户端核心是通用的：只按模型 `embodiment_config` 的 `state.<part>` / `video.<role>` /
`action.<part>` 收发数据，直接消费关节/执行器目标（模型侧负责动作后处理与 `last_action`）；
硬件能力由本仓 `packages/` 下的独立驱动包提供，不存在任务级插件或动作适配器。

## 仓库结构（单仓 + SDK submodule，参考 `litearm-studio`）

```text
litearm-station/
├── src/litearm_station/          # 客户端核心（静态注册驱动/相机，不依赖具体驱动包）
├── packages/                     # 硬件驱动包 monorepo（各自独立 pyproject/wheel）
│   ├── litearm-driver-litearm/           # 真机驱动
│   ├── litearm-driver-litearm-mujoco/    # 仿真驱动 + mujoco 相机 + 场景资产（仅本地保留、不提交）
│   └── litearm-driver-so101/
├── sdk/                          # git submodule（钉住 commit）
│   ├── litearm-python/           # LiteArm SDK（nexform-tech/litearm-python）
│   └── litegrip-python/          # LiteGrip SDK（nexform-tech/litegrip-python）
├── ui/                           # 前端
├── tests/                        # 核心测试
├── Makefile                      # make sdk / install / drivers / test / gates
└── scripts/check_delivery_gates.sh
```

引用方式与 `litearm-studio` 一致：驱动/SDK 都是仓内源码包，按需 `pip install`
后静态 `import`，不使用 entry point 元数据发现；核心对驱动只保留惰性静态注册表。

## 安装

```bash
cd litearm-station
git submodule update --init --recursive     # 拉取 sdk/litearm-python + sdk/litegrip-python
python3 -m pip install -e .                 # 核心 wheel（UI 构建产物随包分发）
python3 -m pip install -e ".[gui]"          # FastAPI + uvicorn（本地 GUI daemon）
python3 -m pip install -e ".[live]"         # av / websockets / opencv / dreamlabs-client
make sdk PY=python3                         # 安装 sdk/ 下的 LiteArm SDK / LiteGrip SDK
```

硬件驱动包在同一个仓库的 `packages/` 下，按需安装（不在核心 wheel 内）：

```bash
python3 -m pip install -e packages/litearm-driver-litearm-mujoco    # 仿真驱动 + mujoco 相机
python3 -m pip install -e "packages/litearm-driver-litearm[real]"    # 真机驱动（SDK 来自 make sdk）
python3 -m pip install -e packages/litearm-driver-so101
```

未安装对应驱动包时，`litearm` / `litearm doctor` / Start 预检会在本地报错并提示安装；
不自动下载或安装任何驱动包。核心不依赖 MuJoCo、LiteArm SDK、权重或研究仓库路径。

## 文件

- `~/.litearm/credentials`（`chmod 600`）：
  `LITEARM_API_URL`、`LITEARM_GATEWAY_URL`、`LITEARM_DATA_URL`、`LITEARM_API_KEY`
- `~/.litearm/station.yaml`：设备 id / 序列号、驱动插件、机械臂 home、相机、策略、心跳/租约参数
- 可用 `LITEARM_HOME`、`LITEARM_STATION_CONFIG`、`LITEARM_CREDENTIALS` 覆盖路径

## 命令

```bash
litearm auth login --api-key lta_... --api-url http://localhost:3000
litearm auth status

litearm setup --serial LA4-A-001 --name "LiteArm 工作台 A" \
  --driver-mode fake --dry-run --yes
litearm devices
litearm doctor
litearm doctor --plugins                   # 列出已发现驱动插件与相机类型
litearm doctor --model <checkpoint-id>     # 预检模型 embodiment_config 与本地 state/相机能力

# 任务名由平台/模型契约决定；dry-run 只读执行，不写电机
litearm robot run --task "demo" --dry-run --duration-s 2
litearm robot run --task "demo" --max-s 10
litearm robot up                            # 租约 + 心跳；stdin 输入 start/stop/home/reset/quit
litearm robot up --autostart --duration-s 30
litearm robot down
litearm robot log -n 40
litearm robot report [TRACE]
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

`robot up` 行为：

- 先拿平台租约 `POST /api/v1/devices/{id}/lease`，每 `station.heartbeat_interval_s` 续租并心跳；
  第二个控制器会被平台 409 拒绝，本机也会被 `~/.litearm/run/<device>.lock` 拒绝；
- 只有 `start`（stdin、`SIGUSR1` 或 `--autostart`）后策略才输出动作；
- `stop` / 断连 / 看门狗超时 / 驱动故障进入安全态（`station.safe_stop`: `home|hold|off`）；
- 动作输出直接按执行器顺序下发（`action` 宽度必须等于 `actuator` 数量，不做截断或猜测）。
- GUI 列表中的“设为当前控制设备”（`/api/devices/bind`）只写本地 `station.yaml` 并重启服务，不会在平台创建或修改绑定。

## 状态 part 与驱动本地 state

- 核心从执行器向量解析 `arm_q`/`joint_pos`、`arm_dq`/`joint_vel` 与按执行器名命名的 part；
- 额外 part（例如仿真/传感器提供的球真值）由驱动插件通过通用
  `local_state_parts()` / `read_local_state_parts(parts)` 提供，核心只按模型
  `embodiment_config.state` 中的 part 名取值；
- 缺少模型要求的 state part 时，Start 预检在本地拒绝并提示安装/启用对应硬件驱动插件；
- `last_action` 等模型状态由模型服务（`model-online`）会话内维护，客户端不再发送。

## 相机注册表

- 核心内置 `fake` / `v4l2` 相机源；其他相机类型（如 `mujoco`）由驱动包静态注册在
  `litearm_station.cameras.CAMERA_PLUGIN_REGISTRY`
  （`mujoco` -> `litearm_driver_litearm_mujoco.cameras:create_mujoco_camera`）；
- `station.yaml` 中相机按通用 `type` 字符串声明；`litearm doctor` 与 Start 前预检会校验
  `type` 是否已注册，缺失时报错并提示安装对应驱动包；
- `CameraManager` 按 role 取帧/缓存/新鲜度/后台采集，供模型 `video.<role>` 与 Live View 使用。

## 策略切换与安全

Live View 选择模型并 Start 时按状态机 `stopping -> switching -> running` 执行；
`action_space=joint` 直接执行模型返回的执行器目标；`action_space=eef` 需通过
`PolicyRegistry.register_eef_mapper(embodiment, mapper)` 显式声明 EEF→关节映射，
没有映射时拒绝启动（`PolicyCompatibilityError`）并进入安全停机。
限幅、速度限摆、可选平滑、看门狗与推理饥饿停机逻辑保持不变。

## Live View 与 GUI

```bash
litearm-station-daemon --fake-driver --no-open --http-port 8765
litearm gui --fake-driver --no-open --http-port 8765
# 前端开发：cd ui && pnpm install && pnpm dev
```

- `live.enabled: true` 时经 `dream.LiveViewClient` 连到推理中继 `/live/robot`，推送相机画面与状态；
- 页面：`/control`（顶部对话模块 + 主控台）、`/devices`、`/settings`；仅绑定 loopback，`/ws` 校验 loopback Host/同源 Origin；
- 对话模块：daemon 提供 `/api/assistant/{meta,new,chat,confirm}` 与 `/api/assistant/sessions/{id}`（SSE 流式，会话存 `~/.litearm/assistant/sessions.db`，Agents SDK `SQLiteSession`）；
- 模型：OpenAI 兼容 `/chat/completions` 端点，经 `openai-agents`（`Agent` / `Runner.run_streamed` / `function_tool`）执行工具调用；工具仅限 `get_status` / `estop` / `stop`（直接执行）与 `start` / `home` / `reset`（前端确认后经 `StationService.command` 执行）以及点位运动 `move_joint` / `move_pose`（前端确认后经 `StationService.move_joint` / `move_pose` 执行，dry-run 下不运动）；`move_pose` 使用 LiteArm SDK 本地 IK（可选 extra `litearm-driver-litearm[ik]`，需要 Pinocchio），缺失时返回 `pose_ik_unavailable`；
- 启用方式：对话默认开启并经平台网关调用（`{gateway_url}/v1/assistant/chat/completions`，设备 token 鉴权，
  厂商 Key 只存在平台）；发布包已内置 assistant 依赖。源码环境安装：`python3 -m pip install -e ".[assistant]"`。
  默认 `~/.litearm/station.yaml` 的 `assistant` 配置：

```yaml
assistant:
  enabled: true
  model: assistant-default   # 平台模型别名
  gateway_path: /v1/assistant
  # base_url: ""             # 可选显式覆盖；留空时由 gateway_url + gateway_path 派生
  # credential: auto         # auto | platform | assistant
  # allow_direct: false      # 仅本地开发直连时设为 true，才读取 LITEARM_ASSISTANT_API_KEY
  max_steps: 8
  timeout_s: 60
  temperature: 0.2
```

  本地直连厂商调试需同时设置 `assistant.allow_direct: true` 并在 `~/.litearm/credentials` 写入 `LITEARM_ASSISTANT_API_KEY=sk-...`；缺凭据/依赖时对话模块显示“未配置”，其余功能不受影响；
- 参数：`--config`、`--credentials`、`--http-port`、`--no-open`、`--fake-driver`、`--dry-run`、
  `--local`、`--ui-dir`、`--state-hz`、`--camera-fps`。

## 测试

```bash
make gates                                       # 合并后的交付门禁
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m pytest -q packages                    # 驱动包测试（先装 packages/）
cd ui && pnpm test
```

## VLA 接入扩展（DreamLabs 兼容）

- 模型列表与预检：`litearm models list [--all] [--json]`、`GET /api/models`；`litearm doctor --model <id>` 同时输出契约、后处理与 `trained_inputs` 检查。
- 策略后处理分层合并：模型默认值 < `station.yaml policy.postprocess` < 设备标定档 `~/.litearm/calibrations/<device_id>.yaml`。
  CLI：`litearm policy postprocess show|import|set|calibrate|reset`；API：`GET/POST /api/policy/postprocess`、
  `POST /api/policy/postprocess/calibrate`、`DELETE /api/policy/postprocess/calibration`；GUI 设置页提供后处理面板。
- 观测窗口与异步预取：`policy.obs_window` / `policy.obs_fps` 每 tick 喂帧；`policy.async_prefetch`（auto/on/off）、
  `policy.sync_above_ms`、`policy.execution_horizon`、`policy.action_hz` 复用 `dream` 的 Window/Pacer/SeamSmoother；
  `policy.chunk_timeout_s` 控制同步等待的 starvation 超时。
- 动作语义：`policy.action_transform` 支持 part 名映射、scale/offset/clip、delta/velocity、夹爪语义。
- EEF 动作空间：`policy.action_space: eef` 与 `policy.eef`（frame/rotation/absolute/tcp/ik）；客户端通过驱动
  `pose_ik_solver()` 本地 FK/IK，观测补 `state.*_eef_xyz/rot6`，动作逐行解为关节块；`litearm calibrate tcp` 维护 TCP。
- 任务感知 state：`perception.providers` + 静态注册表 `litearm_station.perception.STATION_STATE_PROVIDER_REGISTRY`，
  模型 `required_capabilities` 在 preflight 对照插件 `capabilities()`；打包时用 `EXTRA_PLUGINS="<pkg>"` 按需收集。
- Prompt 热更新：Live View 修改 prompt 时调用运行中策略的 `set_task()`（`policy.prompt_hot_reload: true`，默认开启）。
