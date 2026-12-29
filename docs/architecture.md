English | [简体中文](architecture.zh-CN.md)

This document describes the architecture of LiteArm Station for developers and integrators.

# Architecture

## Context

LiteArm Station is the client upper-computer for LiteArm manipulators. It provides
the `litearm` CLI, a local GUI daemon, device registration, heartbeat and lease
management, and policy execution through the official `dreamlabs-client` to the
`inference/` compatibility link. It does not contain model weights or task-specific
plugins.

## Components

| Component | Responsibility | Depends on |
|---|---|---|
| `src/litearm_station` | CLI, GUI daemon, config, policy client, control loop, driver and camera registries | NumPy, PyYAML, optional FastAPI/dreamlabs-client |
| `packages/litearm-driver-litearm` | Real LiteArm hardware driver and URDF geometry assets | core, LiteArm SDK |
| `packages/litearm-driver-so101` | SO-101 driver | core |
| `packages/litearm-driver-litearm-mujoco` | Optional local-only MuJoCo simulation driver, camera, and assets (not committed) | core, real driver, MuJoCo |
| `sdk/litearm-python`, `sdk/litegrip-python` | Pinned SDK git submodules installed with `make sdk` | git submodules |
| `ui` | React frontend bundled into `ui_dist.zip` | Node.js, pnpm |

## Data flow

1. The operator configures `~/.litearm/station.yaml` and credentials.
2. `litearm robot up` acquires a platform lease, starts heartbeat, and opens the
   configured hardware driver through the static driver registry.
3. Observations from actuators, local state parts, and registered cameras are sent
   to the policy endpoint; returned joint targets are validated and written to the
   driver through the safety controller.
4. Camera frames and state are optionally streamed through Live View.

## Boundaries

- Core code stays generic; hardware-specific behavior lives in `packages/` driver
  packages referenced by static registries.
- Model weights and model configuration live in `model-bundles/` and `model-online`,
  never in this repository.
- The MuJoCo simulation driver package is kept only on local developer machines
  and is intentionally ignored by git.

## Decisions

- Drivers are resolved through static registries (`DRIVER_PLUGIN_REGISTRY`,
  `CAMERA_PLUGIN_REGISTRY`) instead of entry points, matching the direct-import
  style used by `litearm-studio`.
- SDKs are pinned as git submodules under `sdk/` and installed by `make sdk`.
- Hardware driver packages share one repository with the core but remain separate
  installable distributions so real hardware deployments do not install MuJoCo.
