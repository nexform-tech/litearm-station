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

## 文档

- [文档索引](docs/index.zh-CN.md)
- [安装与验证](docs/setup.zh-CN.md)
- [架构](docs/architecture.zh-CN.md)
