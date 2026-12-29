# litearm-station（LiteArm 客户端上位机）

`litearm` 命令行工具：配置向导、设备注册、在线心跳、单控制者租约、`robot run/up/down`，
推理继续复用 `dreamlabs-client` → `inference/` 兼容链路。

## 安装

```bash
cd litearm-station
python3 -m pip install -e .
```

依赖：`numpy`、`PyYAML`（平台 HTTP 客户端只用标准库）。Live View 另需 `av`（PyAV，自带
libvpx）、`websockets` 与 `opencv`（`pip install -e ".[live]"`）；`dream` 客户端未安装时可通过
`LITEARM_DREAM_CLIENT_PATH` 指向包含 `dream` 的 site-packages（或 `pip install dreamlabs-client`）。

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

# 4. 任务（dry-run 只读关节，不驱动电机）
litearm robot run --task "bounce" --dry-run --duration-s 2
litearm robot run --task "bounce" --max-s 10

# 5. 在线待命（租约 + 心跳；stdin 可输入 start/stop/home/reset/quit）
litearm robot up
litearm robot up --autostart --duration-s 30
litearm robot up --driver-mode mujoco --live   # 仿真 + Live View

# 6. 平滑停机（SIGTERM → Stop/Home → 释放租约 → OFFLINE）
litearm robot down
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
控制环（`StationController` + `RemoteBouncePolicy`）不感知 Live View，bridge 失败只记日志不阻塞控制环。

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
