# litearm-station（LiteArm 客户端上位机）

`litearm` 命令行工具：配置向导、设备注册、在线心跳、单控制者租约、`robot run/up/down/log/report`，
推理走官方 `dreamlabs-client` → `inference/` 兼容链路。客户端职责边界与 DreamLabs 一致：
核心不认识具体机械臂和任务；硬件走驱动插件包，任务/模型契约走模型记录里的
`embodiment_config`（`state`/`action` part 区间 + `video` 角色）与 `prompt`。
CLI 的命令与交互参照 DreamLabs CLI（<https://docs.dreamlabs.ai/>）。

## 安装

```bash
cd litearm-station
python3 -m pip install -e .
# 驱动插件按需安装（不在核心包里）：
python3 -m pip install -e packages/litearm-driver-litearm   # LiteArm 真机/MuJoCo 驱动（含可选夹爪执行器）
python3 -m pip install -e packages/litearm-driver-so101     # SO-101 驱动
python3 -m pip install -e packages/litearm-observer-ball    # 球观测提供者插件（仿真真值 / 真机 UDP+EKF）
python3 -m pip install -e packages/litearm-adapter-pingpong # 颠球动作适配器插件
```

核心依赖只有 `numpy`、`PyYAML`（平台 HTTP 客户端只用标准库）。Live View 另需 `av`（PyAV，自带
libvpx）、`websockets` 与 `opencv`（`pip install -e ".[live]"`）；`dream` 客户端未安装时可通过
`LITEARM_DREAM_CLIENT_PATH` 指向包含 `dream` 的 site-packages（或 `pip install dreamlabs-client`）。
未安装对应驱动插件时 `litearm` 会报错并提示安装命令；旧的 `driver.mode: real|mujoco` 仍映射到
`litearm` 插件（`config: {mode: real|mujoco}` 覆盖）。

## 文件

- `~/.litearm/credentials`（`chmod 600`）：
  `LITEARM_API_URL`、`LITEARM_GATEWAY_URL`、`LITEARM_DATA_URL`、`LITEARM_API_KEY`
- `~/.litearm/station.yaml`：设备 id / 序列号、驱动、机械臂 home、相机、策略、心跳/租约参数
- 可用 `LITEARM_HOME`、`LITEARM_STATION_CONFIG`、`LITEARM_CREDENTIALS` 覆盖路径

## 命令

```bash
# 1. 登录：验证 key（GET /api/v1/me）并写入 credentials
litearm auth login --api-key lta_... --api-url http://localhost:3000
litearm auth status

# 2. 向导：发现串口/相机，dry-run，保存 station.yaml，POST /api/v1/devices/register
litearm setup --serial LA4-A-001 --name "LiteArm 工作台 A" \
  --driver-mode fake --dry-run --yes

# 3. 设备列表 / 健康检查
litearm devices
litearm doctor

# 4. 任务（dry-run 真实调模型但只读执行，不写电机；模型不可达时退化为只读关节采样）
litearm robot run --task "bounce" --dry-run --duration-s 2
litearm doctor --model local/litearm-pingpong-v3-7750   # 输出契约匹配结果（part/视频角色/适配器/插件）
litearm robot run --task "bounce" --max-s 10

# 5. 在线待命（租约 + 心跳；stdin 可输入 start/stop/home/reset/quit）
litearm robot up
litearm robot up --autostart --duration-s 30
litearm robot up --driver-mode mujoco --live   # 仿真 + Live View

# 6. 平滑停机（SIGTERM → Stop/Home → 释放租约 → OFFLINE）
litearm robot down

# 7. 日志与本地检查（对齐 dreamcli robot log / report 的 PASS/PROBLEM 输出）
litearm robot log -n 40
litearm robot report [TRACE]     # 也可用 litearm doctor 检查平台/凭据/策略端点
```

`robot up` 行为：

- 先拿平台租约 `POST /api/v1/devices/{id}/lease`，每 `station.heartbeat_interval_s` 续租并心跳；
  第二个控制器会被平台 409 拒绝，本机也会被 `~/.litearm/run/<device>.lock` 拒绝；
- 只有 `start`（stdin、`SIGUSR1` 或 `--autostart`）后策略才输出动作；
- `stop` / 断连 / 看门狗超时 / 驱动故障进入安全态（`station.safe_stop`: `home|hold|off`）；
- 断线后指数退避重连；API Key 被吊销（401/403）直接退出；
- 周期性打印心跳 RTT、策略 RTT（p50/p95/max）、掉帧与失败统计。

## Live View（实时画面 + 网页操作）

`robot up`（以及本地 GUI daemon）在 `live.enabled: true` 时通过 `dream.LiveViewClient` 连到
推理中继 `/live/robot`，把相机画面（VP8）、状态、关节角和模型 RTT 推到平台 `/live`；网页上的
Start / Stop / Home / Reset / 任务文本会经中继回到 `StationService.command()`，与本地命令同一入口。
控制环（`StationController` + `RemoteEmbodimentPolicy`）不感知 Live View，bridge 失败只记日志不阻塞控制环。
策略按模型记录里的 `embodiment_config` 组装观测并解析动作；模型不提供时回退到 `station.yaml` 的
`policy.embodiment_config`（旧的 `observation_schema`/`action_schema` 仍兼容解析）。启动前会检查
当前驱动/观测插件能否提供模型需要的全部 `state` part，缺失时拒绝 Start 并保持安全态。

```bash
# 仿真：MuJoCo 实时节拍 + 离屏相机 + Live View
litearm --config ~/.litearm/station.yaml robot up          # 示例见 examples/station.mujoco-live.yaml
litearm robot up --driver-mode fake --live                 # 假驱动 + 假相机快速联调
litearm robot up --no-live                                 # 强制关闭 Live View
```

`station.yaml` 相关字段：

- `live`: `enabled`（默认 false）、`robot_id`（空用 `robot.id`，即平台设备 id）、`relay_url`
  （空用 credentials 的 `gateway_url`）、`cameras`（空用全部 `cameras`）、`fps`、`model`
  （空用 `policy.checkpoint`）、`prompt`（默认任务文本）、`face_blur`、`model_fixed`（默认 true：
  页面只展示固定模型；设 false 时 Start 会读取查看者在页面选择的 `(checkpoint, action_space)`，
  经 `command_handler(command, selection=LiveModelSelection(...))` 交给控制环，并在状态流中上报
  实际运行的模型；`live.model`/`policy.checkpoint` 作为未选择时的回退模型，须至少有一个非空）。
  心跳/注册的 `capabilities` 会带 `model_fixed` 与 `supports_model_selection`，供平台决定是否展示选择器。
- `cameras.<name>`: `type`（`""`/`v4l2`/`fake`/`mujoco`）、`width`/`height`；`mujoco` 用
  `scene_camera` 指定场景命名相机，或同时给 `lookat/distance/azimuth/elevation` 用自由相机。
- `driver.realtime`（MuJoCo 按墙钟 50Hz 步进）、`station.ball_drop_height_m` 与
  `station.ball_drop_velocity`（Start/Reset 时把球放到球拍上方并给初速度，仅仿真驱动生效）。
- 未见相机配置时 `live` 会退回一个合成 `camera`（移动图案），便于 fake 驱动联调。

环境检查（P0）：一次性回环验证与 MuJoCo 离屏渲染（无 `DISPLAY` 时默认 `MUJOCO_GL=egl`）
记录见 `nexform-embodied-platform/docs/live-view.md`。

### 驱动插件与本体描述（B13）

`drivers/base.py` 提供通用 `RobotDriver` 接口（`open/close/state/command/tick/ramp_to/torque_off/estop`），
`ArmDriver` 作为兼容旧 7 自由度驱动的基类保留原有语义。每个驱动通过 `describe()` 返回
`embodiment.EmbodimentDescription`，`capabilities()` 返回可序列化的能力快照（关节数、限位、夹爪、
臂数/是否双臂、是否有移动底盘、支持的 `action_space`、相机角色、home 等）。
本批只定义本体描述并使用内置描述（`litearm-pingpong`/`litearm`、`fake-7dof`/`fake`、`generic-7dof`），
控制环仍沿用现有 27 维观测，观测/动作映射在后续批次接入。

`station.yaml` 的 `driver` 支持“插件名 + 配置”，旧配置（只有 `backend`/`mode`）继续兼容：

```yaml
driver:
  plugin: litearm          # 内置：fake / litearm / mujoco（mujoco 等价于 litearm + mode=mujoco）
  config:
    mode: mujoco           # litearm 插件：real | mujoco；config 覆盖旧字段
    realtime: true
```

- 未写 `plugin` 时按旧规则解析：`mode: fake` -> `fake`，`mode: real|mujoco` -> `litearm`；
- 内置驱动仍可读取旧字段（`driver.mode`/`project_dir`/`realtime`、`arms.*`、`station.max_speed`），
  `driver.config` 中的同名键优先；未知选项直接报 `DriverPluginError`；
- 外部驱动以独立包安装，在 `litearm_station.drivers` entry point 组注册插件名，值为工厂
  `factory(ctx: DriverContext) -> RobotDriver`（也支持直接注册 `RobotDriver` 子类并用 `driver.config` 实例化）。
  `ctx.options` 为 `driver.config`，另带 `read_only`、`home`、`max_joint_speed`、`cfg`；
  dry-run 要求插件返回 `read_only=True` 的驱动，否则拒绝创建；
- 插件缺失/未安装依赖（`ImportError`/`ModuleNotFoundError`）、工厂异常、返回类型不符都会转成
  `DriverPluginError` 并给出插件名与原因；内置插件名（`fake`/`litearm`/`mujoco`）不能被外部包覆盖。
- 心跳/注册的 `capabilities` 新增 `driver_plugin` 字段；旧的 `driver`/`driver_mode` 字段保持不变。

### 策略切换状态机与安全（B12）

Live View 选择新模型并 Start（`StationService.command("start", selection=...)`）时，控制环按以下状态机执行：

```text
任意状态（含 running） -> stopping（安全停机/回停） -> switching（释放旧会话 -> 打开新策略）
                                                          |-> running（校验通过）
                                                          `-> safe_stop / error（任何一步失败）
```

- `stopping` 先按 `station.safe_stop`（`home|hold|off`）停稳并回停，再释放旧策略会话（`policy.close()`）；
- `switching` 由策略工厂/适配器打开新会话（`dream.DreamClient.policy({"checkpoint": ...})` 及模型列表/可服务校验），
  校验通过后才调用 `complete_switch` 进入 `running`；模型不可用、schema/动作空间不匹配、超时等任何异常都会
  `fail_switch` 进入 `safe_stop`（安全停机本身失败则 `error`），并清除策略、不再驱动电机；
- 急停（`estop`）始终优先于切换与远程指令，切换过程中触发急停不会回到 `running`；
- EMA、关节限幅、速度限摆、看门狗与推理饥饿停机逻辑保持不变。

策略工厂不再写死单一 `RemoteBouncePolicy`：`station/policy.py` 的 `PolicyRegistry` 按
`(embodiment, action_space)` 选择适配器（内置 `BouncePolicyAdapter` 支持 `litearm-pingpong` + `joint`）。
`action_space=joint` 直接输出 7 维归一化关节目标；`action_space=eef` 必须通过
`PolicyRegistry.register_eef_mapper(embodiment, mapper)` 显式声明 EEF→关节映射（IK 或模型 schema），
没有映射时拒绝启动（`PolicyCompatibilityError`，不猜测），并进入安全停机。

MuJoCo 仿真端到端验证记录（2026-12-29）：用 `examples/station.mujoco-live.yaml` 同款配置（`mujoco` 驱动 +
`live.model_fixed=false`），通过 `LiveViewBridge` 模拟页面选择并 Start：
1. 选择 `local/litearm-pingpong-v3-7750` + `joint` → `running`，策略被调用；
2. 运行中切换到 `local/litearm-pingpong-400` + `joint` → 先安全停稳、关闭旧策略（旧策略调用数不再增长），
   打开新策略后 `running`，状态流上报 `("local/litearm-pingpong-400", "joint")`，`switches=2`；
3. 请求 `eef` → 因未声明显式 EEF→关节映射被拒绝，进入 `safe_stop`，机械臂保持静止（漂移 < 1e-6 rad）；
4. 重启后请求不存在的 checkpoint → 进入 `safe_stop` 并返回错误原因。

## 图形界面（本地 daemon + 浏览器/嵌入式窗口）

```bash
# 安装 GUI 依赖（CLI-only 安装仍可用）
python3 -m pip install -e ".[gui]"          # FastAPI + uvicorn
python3 -m pip install -e ".[ui]"           # 可选：pywebview 嵌入式窗口

# 构建前端（输出 ui/dist/，daemon 自动托管）
cd ui && pnpm install && pnpm build && cd ..

# 启动：默认只监听 127.0.0.1:8765（被占用自动换端口），未安装 pywebview 时回退 --no-open
litearm-station-daemon --fake-driver --no-open --http-port 8765
litearm gui --fake-driver --no-open --http-port 8765   # 等价入口

# 前端开发（Vite 代理 /api 与 /ws 到 daemon）
cd ui && pnpm dev
```

- 页面：`/control`（关节/状态/Start/Stop/Home/Reset/E-STOP/指标/相机/日志）、`/devices`
  （API Key 登录、设备列表、注册向导 + dry-run 测试）、`/settings`（`station.yaml` 受控编辑）、
  `/logs`（实时日志、历史回读、CSV/JSONL 导出）。
- 参数/环境变量：`--config`、`--credentials`、`--http-port`（`LITEARM_GUI_PORT`）、
  `--no-open`、`--fake-driver`、`--dry-run`（只读，拒绝所有运动命令）、`--local`（显式本地模式，
  不要求平台租约；fake 驱动在无平台凭据时自动本地）、`--ui-dir`（`LITEARM_UI_DIR`）、
  `--state-hz`（`LITEARM_STATE_HZ`）、`--camera-fps`（`LITEARM_CAMERA_FPS`）。
- 安全：只绑定 loopback；`/ws` 校验 loopback Host + 同源 Origin（无 Origin 的本地客户端放行）；
  `estop` 走独立通道直接调用 `controller.emergency_stop`；所有运动命令经过
  `StationController`（CLI 与 GUI 共用 `gui/service.py` 的 `StationService`）。
- 日志：`~/.litearm/logs/station.jsonl`（可用 `LITEARM_LOG_DIR` 覆盖），JSONL 轮转写入并实时推送；
  API Key 等敏感值自动脱敏；导出默认写到 `~/.litearm/exports/`（有窗口时弹原生保存对话框）。
- 接口：`/api/health`、`/api/meta`、`/api/status`、`/api/control`、`/api/devices`、`/api/devices/current`、`/api/devices/bind`、
  `/api/auth/status`、`/api/auth/login`、`/api/discovery`、`/api/setup/dry-run`、
  `/api/setup/register`、`/api/config`、`/api/logs`、`/api/export`、`/api/service/restart`、
  `/api/camera/{name}/mjpeg`、`/ws`。

## 测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
cd ui && pnpm test
```

`arm-upper-computer/settings.py` 与 `policy_client.py` 只是兼容 shim，实现已抽到
`litearm_station.settings` / `litearm_station.policy_client`，原有
`litearm_deploy_bounce.py --policy-backend platform` 行为不变。

### 通用控制环、动作块与第二家机械臂（B14）

`station/tasks.py` 把任务抽象为 `Task`：`BounceTask` 保留原 27 维颠球观测；`GenericTask` 由
本体描述（`embodiment`）与 `policy.observation_schema`（`parts` 支持 `joint_pos`、
`joint_vel`、`last_action`、`ball_pos`、`ball_vel`，可选 `center`/`scale`/`dim`）构造观测。
`policy.action_schema` 声明动作 part 宽度，`action_space=joint` 直接关节目标，`eef` 必须提供显式
映射（无映射拒绝启动）。

动作块在 `station/chunks.py` 实现：模型可返回 `[H, D]` 动作块（`action_hz` 默认取
`policy.action_hz`），控制环按 `action_hz` 缓存并线性插值播放，仅在块即将耗尽时请求下一块；
块迟到/为空/超时时按协议执行 **hold → decelerate → safe stop**（`policy.chunk_hold_s`、
`chunk_decelerate_s`、`chunk_timeout_s`）。限幅、EMA、看门狗、急停始终优先于动作块。

第二家厂商机械臂以仿真插件 `so101` 接入（`drivers/so101.py`，6 自由度 SO-101，含夹爪）：

```yaml
robot:
  embodiment: so101
driver:
  plugin: so101
  config:
    max_joint_speed: 0.8
arms:
  follower_l:
    home: [0.0, -0.5, 0.8, -0.3, 0.0, 0.2]
```

认证测试套件（dry-run、限幅、急停、断连、看门狗、长稳）：

```bash
python -m litearm_station.certification --config ~/.litearm/station.yaml --plugin so101
```

`tests/test_so101_integration.py` 验证同一客户端完成绑定、Live View、页面选择模型 Start 推理。
