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

## 文档

- [文档索引](docs/index.zh-CN.md)
- [安装与验证](docs/setup.zh-CN.md)
- [架构](docs/architecture.zh-CN.md)
