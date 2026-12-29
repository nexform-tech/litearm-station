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

## 故障排查

**提示需要 `Python 3.10+`**

升级解释器，或在运行 `make` 时通过 `PY` 指定较新的 Python。

**`unknown driver plugin 'litearm'`**

从 `packages/` 安装对应驱动包，并用 `litearm doctor --plugins` 确认。

**`LiteArm SDK (litearm) is not installed`**

在仓库根目录运行 `make sdk` 安装钉住版本的 SDK submodule。
