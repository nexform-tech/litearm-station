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

## Device binding and rotating the platform API key

Device binding happens only on explicit client actions (`litearm setup` or the GUI devices page button). Starting or restarting the client only leases and heartbeats; it never registers the device again:

1. Create a platform API key with the `devices:write` scope on the web page.
2. Run `litearm auth login --api-key ... --api-url ...`.
3. Run `litearm setup --serial <stable serial> --name ...`, or click "Save & bind / Update binding" on the GUI devices page.

- `serial` is the device's unique identifier inside the tenant. Use a stable hardware serial on real robots; changing it makes the platform treat the device as new.
- Re-binding only refreshes the snapshot (name, model, firmware/SDK versions, capabilities) and keeps the device ID and first binding time unchanged.
- Rotating the platform API key: create a new key on the platform, save it with `litearm auth login`, then click "Update binding / rotate key" on the GUI devices page (or rerun `litearm setup` with the same serial). The platform only updates the current binding key; the first binding time stays unchanged.
- The client does not send a random `Idempotency-Key`; it relies on the platform's idempotent upsert by tenant + serial, so rotating the key cannot hit a cached response from the old key.
- "Use as current device" in the GUI device list (`/api/devices/bind`) only rewrites the local `station.yaml` and restarts the service; it never creates or changes a platform binding.

## Troubleshooting

**`Python 3.10+` required**

Upgrade the interpreter or point `PY` at a newer Python when running `make`.

**`unknown driver plugin 'litearm'`**

Install the requested driver package from `packages/` and confirm with
`litearm doctor --plugins`.

**`LiteArm SDK (litearm) is not installed`**

Run `make sdk` from the repository root to install the pinned SDK submodules.
