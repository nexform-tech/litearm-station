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

1. 在平台网页创建带 `devices:write` 权限的 API Key。
2. 执行 `litearm auth login --api-key ... --api-url ...` 保存凭据。
3. 执行 `litearm setup --serial <稳定序列号> --name ...`，或在 GUI 设备页点击“保存并绑定 / 更新绑定信息”。

- serial 是设备在租户内的唯一标识，真机请使用稳定的硬件序列号；更改 serial 会被平台当作新设备。
- 重复绑定只更新设备快照（名称、型号、固件/SDK 版本、能力）并保持设备 ID 与首次绑定时间不变。
- 更换平台 API Key：在平台创建新 Key → 客户端 `litearm auth login` 保存新 Key → 在 GUI 设备页点击“更新绑定信息 / 更换平台密钥”（或重新执行 `litearm setup` 同一 serial）。平台只更新当前绑定密钥，首次绑定时间不变。
- 客户端注册不发送随机 `Idempotency-Key`，依赖平台按租户 + serial 的幂等 upsert；避免更换 Key 后命中旧请求缓存而跳过密钥更新。
- GUI 列表中的“设为当前控制设备”（`/api/devices/bind`）只写本地 `station.yaml` 并重启服务，不会在平台创建或修改绑定。

## 故障排查

**提示需要 `Python 3.10+`**

升级解释器，或在运行 `make` 时通过 `PY` 指定较新的 Python。

**`unknown driver plugin 'litearm'`**

从 `packages/` 安装对应驱动包，并用 `litearm doctor --plugins` 确认。

**`LiteArm SDK (litearm) is not installed`**

在仓库根目录运行 `make sdk` 安装钉住版本的 SDK submodule。
