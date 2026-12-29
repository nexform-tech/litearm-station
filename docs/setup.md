English | [简体中文](setup.zh-CN.md)

This guide installs and verifies LiteArm Station for developers and operators.

# Setup

## Prerequisites

- Python 3.10 or newer.
- git with submodule support.
- Node.js 20 and pnpm only when developing the UI under `ui/`.

## 1. Install dependencies

```bash
cd litearm-station
git submodule update --init --recursive
python3 -m pip install -e ".[test,gui]"
make sdk PY=python3
```

Install hardware driver packages on demand:

```bash
python3 -m pip install -e "packages/litearm-driver-litearm[real]"   # real LiteArm arm
python3 -m pip install -e packages/litearm-driver-so101             # SO-101
```

## 2. Build

The Python packages are pure Python and need no build step. The UI bundle is
packaged in `src/litearm_station/ui_dist.zip`; when changing the UI run:

```bash
cd ui && pnpm install && pnpm build
```

## 3. Verify

```bash
make gates
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -q tests
litearm --help >/dev/null
```

Expected result: delivery gates pass, the core test suite passes, and the CLI
prints its help text.

## Troubleshooting

**`Python 3.10+` required**

Upgrade the interpreter or point `PY` at a newer Python when running `make`.

**`unknown driver plugin 'litearm'`**

Install the requested driver package from `packages/` and confirm with
`litearm doctor --plugins`.

**`LiteArm SDK (litearm) is not installed`**

Run `make sdk` from the repository root to install the pinned SDK submodules.
