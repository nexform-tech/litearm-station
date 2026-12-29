# packages/（硬件驱动包 monorepo）

本仓单仓内的硬件驱动子包：一个仓库、多个独立构建的 wheel，与核心 `litearm-station`
一起版本管理。核心通过静态注册表（`litearm_station.drivers.DRIVER_PLUGIN_REGISTRY` /
`litearm_station.cameras.CAMERA_PLUGIN_REGISTRY`）引用它们，不使用 entry point 发现；
只包含驱动包，不包含任务级观测插件或动作适配器。

| 子包 | 用途 | extras | 静态注册名 |
| --- | --- | --- | --- |
| `litearm-driver-litearm` | LiteArm 真机驱动（可选真机夹爪）；不含仿真代码/资产 | `real` | driver `litearm` |
| `litearm-driver-litearm-mujoco` | LiteArm MuJoCo 仿真驱动、相机与仿真资产（含可选仿真球真值本地 state 来源）；仅开发/演示，不驱动真机。**仅本地保留、已 gitignore 不提交** | — | driver/camera `mujoco` |
| `litearm-driver-so101` | SO-101 驱动 | — | driver `so101` |

依赖方向：`litearm-driver-litearm-mujoco` → `litearm-driver-litearm` → `litearm-station`；
真机驱动与客户端核心不依赖仿真驱动或任何仿真资产。

## 安装

```bash
# 在仓库根目录（../）先装核心
pip install -e ".[test,gui]"

# 真机工作站：只装真机驱动
pip install -e "packages/litearm-driver-litearm[real]"

# 仿真/演示（仅在有本地副本的机器上）：再装独立仿真驱动（MuJoCo 场景资产随该 wheel 分发）
# 注意：packages/litearm-driver-litearm-mujoco 已被 .gitignore 忽略，不随仓库提交。
pip install -e packages/litearm-driver-litearm-mujoco

pip install -e packages/litearm-driver-so101

# LiteArm SDK：本仓 git submodule（sdk/），统一从根目录安装
make sdk
```

- LiteArm SDK（`litearm` / `litegrip`）来自本仓 `sdk/` submodule（钉住 commit），由 `make sdk` 安装；真机连接时运行时 `import litearm`，缺失会提示运行 `make sdk`。
- `litearm-driver-litearm-mujoco` 自带 MuJoCo 场景资产，不依赖研究仓库或仿真工作站路径。
- 仿真球真值默认关闭；在 `driver.config.ball_state` 中启用后提供本地 state part `ball_pos`/`ball_vel` 与 `reset_episode()` 落球复位：

```yaml
driver:
  plugin: mujoco
  config:
    ball_state:
      enabled: true
      ready_center: [0.44, 0.0, 0.36]
      drop_height_m: 0.25
      drop_velocity: [0.0, 0.0, -0.3]
```
