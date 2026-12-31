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
| `src/litearm_station/assistant` | Chat dialog backend: SSE streaming, SQLiteSession history under `~/.litearm/assistant/`, OpenAI-compatible chat provider and Agents SDK tool-calling harness (get_status/estop/stop safe; start/home/reset/move_joint/move_pose confirm-gated; move_pose local IK comes from the driver's optional `pose_ik_solver()` capability) | core, `sse-starlette` (GUI extra), `openai` + `openai-agents` (assistant extra) |
| `ui` | React frontend bundled into `ui_dist.zip` (control page: assistant module above the main console; camera view inside the assistant module) | Node.js, pnpm |

## Data flow

1. The operator configures `~/.litearm/station.yaml` and credentials.
2. `litearm robot up` acquires a platform lease, starts heartbeat, and opens the
   configured hardware driver through the static driver registry.
3. Observations from actuators, local state parts, and registered cameras are sent
   to the policy endpoint; returned joint targets are validated and written to the
   driver through the safety controller.
4. Camera frames and state are optionally streamed through Live View.
5. The GUI assistant module talks to `/api/assistant/*` on the loopback daemon: chat
   turns stream SSE events (`delta`, `tool_call`, `tool_result`, `confirm_required`,
   `done`, `error`) from a pluggable provider; phase 1 uses a placeholder echo provider.

## Boundaries

- Core code stays generic; hardware-specific behavior lives in `packages/` driver
  packages referenced by static registries.
- Model weights and model configuration live in `model-online/bundles/`,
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

## Client-side VLA adaptation

The policy layer keeps the DreamLabs wire unchanged and adds optional client adapters: every control tick feeds
`DreamClient`'s frame `Window` (`obs_window`/`obs_fps`); a single worker thread prefetches chunks using `Pacer`
(`refill_due`/`mode`/`commanded`) while `StationController.ChunkPlayer` aligns install offsets; `ActionTransform`
maps action parts/semantics; `EefToJointMap` + `EefStateProvider` provide local FK/IK over the driver's
`pose_ik_solver()`; `perception.StateProvider` plugins contribute task state parts; `policy.postprocess` merges model
defaults, `station.yaml` and the per-device calibration file. Network calls stay off the command lock; estop remains
lock-free and invalidates buffered replies.
