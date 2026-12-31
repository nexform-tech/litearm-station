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

The GUI chat module uses the platform gateway by default and needs the optional assistant SDKs
(`openai`, `openai-agents`, `sse-starlette`). Release bundles already include them offline; for a
source checkout install them with:

```bash
python3 -m pip install -e ".[assistant]"
```

After `litearm auth login` and `litearm setup` the assistant derives `{gateway_url}/v1/assistant`
from the existing credentials and uses the device token; no vendor API key is stored on the station.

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

1. Create a platform API key with the `devices:write` scope on the web page (used only for register / rebind / credential rotation).
2. Run `litearm auth login --api-key ... --api-url ...`.
3. Run `litearm setup --serial <stable serial> --name ...`, or click "Save & bind / Update binding" on the GUI devices page.
4. The first bind/claim returns a one-time `device_token` (`lta_dev_...`) with `devices:read/write`,
   `models:read`, `inference:invoke` and `live:connect`. Save it for runtime (`litearm auth login --api-key
   <device_token> --api-url ...`); it is used for heartbeat, lease, `/v1/get_action`, `/v1/models` and Live
   View. Legacy deployments without a device token need one platform key with `devices:write` + `models:read`
   + `inference:invoke` + `live:connect`.

- `serial` is the device's unique identifier inside the tenant. Use a stable hardware serial on real robots; changing it makes the platform treat the device as new.
- Re-binding only refreshes the snapshot (name, model, firmware/SDK versions, capabilities) and keeps the device ID and first binding time unchanged.
- Binding keys cannot be silently replaced: another same-tenant key registering the same serial is rejected
  with 409 `device_already_bound` and audited (`device.rebind_rejected`). Use the bound key or a platform admin
  to call `POST /api/v1/devices/{id}/credentials/rotate` (old `lta_dev_` token is revoked immediately; inference
  key cache TTL is 5s) or `DELETE /api/v1/devices/{id}/credentials` to unbind before registering with a new
  key. Re-registering with the same bound key only refreshes the snapshot and keeps id/first binding time.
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


## Timeout semantics and safe stop

- `policy.retries` defaults to `0` and only applies to explicit "not executed" refusals (`pool_warming`,
  `rate_limited`, `queue_timeout`, `pool_full` with `retryable=true`).
- `get_action` timeouts and protocol errors (result unknown) are **never retried**: the control loop enters
  safe stop (`station.safe_stop`) and calls `reset_episode()`; recovery requires an explicit `start` or
  restart. This prevents double execution and double billing.

## Task/perception state plugins (`ball_state`, ...)

The core `StateResolver` only provides body state (`arm_q`, `arm_dq`, ...). Task observations (for example
`ball_pos`/`ball_vel` for the ping-pong model, capability `ball_state`) come from a driver or task perception
plugin implementing `local_state_parts()` / `read_local_state_parts()`. Model bundles declare
`required_capabilities` in `manifest.json`; preflight reports missing parts together with the capability
names and a fix hint. Use `litearm-demo-core` (only `arm_q`/`arm_dq`) for out-of-the-box verification.


## Action postprocess and last_action (Phase 2)

Contract v2 bundles (for example `litearm-pingpong-v3-7750`) no longer run robot postprocess in
model-online; configure it in `station.yaml`:

```yaml
policy:
  postprocess:
    window: {ready: [...], span: [...]}   # normalized [-1,1] model output -> joint window
    ema_alpha: 0.3
    max_speed: 1.0
    level_offset: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # per-device calibration
```

Order: model-side scale/clip -> window -> EMA -> slew -> level_offset -> joint limits -> driver.
`last_action` feedback is the target actually written to the driver on the previous tick.
`POSTPROCESS_IN_STATION=off` temporarily falls back to the legacy v1 server-side postprocess chain.
Initial values live in the bundle `manifest.json` under `postprocess.station_postprocess`.


> Deprecation: `policy.observation_schema` / `policy.action_schema` /
> `policy.embodiment_config` contract fallback fields are deprecated (loading emits a
> `DeprecationWarning`) and will be removed after one release cycle. Runtime contracts come from
> the platform `GET /api/v1/models` `embodiment_config`; keep local fields only for offline test fixtures.

## VLA adaptation (client side)

- **Model list / preflight**: `litearm models list [--all] [--json]` or `GET /api/models` (cached 30s) reports
  embodiment/contract compatibility reasons; GUI device wizard offers a model dropdown.
- **Postprocess layers**: model defaults < `policy.postprocess` in `station.yaml` < device calibration
  `~/.litearm/calibrations/<device_id>.yaml`. Use `litearm policy postprocess show|import|set|calibrate|reset`
  (calibration requires `--yes`, writes only with `--apply`), `GET/POST /api/policy/postprocess`,
  `POST /api/policy/postprocess/calibrate` (`dry_preview=true` previews), `DELETE /api/policy/postprocess/calibration`,
  or the GUI Settings panel. Calibration passes through controller limits/slew/EMA, rejects offsets above
  `min(0.2 rad, span/2)` or stddev > 0.02, and aborts on estop without writing.
- **Observation window / async pacing**: `policy.obs_window` (default 9) and `policy.obs_fps` (default 5) feed every
  control tick into DreamClient's frame Window. The first chunk of an episode is synchronous; later chunks are
  prefetched on a worker thread using DreamClient `refill_due()`/`mode`/`get_action(commanded=...)`, with
  `policy.async_prefetch` (`auto|on|off`), `policy.sync_above_ms`, `policy.execution_horizon`, `policy.action_hz`.
  Prefetched chunks skip rows consumed during the round trip (`ChunkPlayer.push(..., start_offset=...)`).
  Timeouts/protocol errors remain `result_unknown=True` -> immediate safe stop.
- **Action semantics**: `policy.action_transform` maps contract action parts to actuators by name/kind or explicit
  `actuator(s)`, applies `scale/offset/clip`, `mode: delta|velocity`, and gripper conventions
  (`closed0_open1`/`normalized`/`raw`, `binarize`, `invert`). Unknown or unmappable parts fail preflight.
- **EEF action space**: set `policy.action_space: eef` and `policy.eef` (`frame`, `rotation: rot6|rotvec|quat|rpy`,
  `absolute`, `tcp: {xyz, rpy}`, `ik: {max_joint_delta, on_failure: stop|hold}`). Observations add
  `state.<prefix>_eef_xyz/rot6` via driver FK; actions are solved row-by-row with the driver's `pose_ik_solver()`
  (same local IK as `move_pose`). `litearm calibrate tcp` shows/sets/resets the TCP offset.
- **Prompt hot reload**: Live View prompt changes update the running policy (`set_task`) without stopping when
  `policy.prompt_hot_reload: true` (default); set false or a model declaring `prompt_immutable` to keep stop/restart.
- **Perception state plugins**: configure `perception.providers` / `perception.config`; plugins implement
  `litearm_station.perception.StateProvider` and register in `STATION_STATE_PROVIDER_REGISTRY`. Providers are opened
  at `StationService.start()` and closed at shutdown; missing `required_capabilities` fail preflight with an install
  hint. Single-file builds collect optional plugins via `EXTRA_PLUGINS="pkg-a pkg-b"`.
- **Trained-input warnings**: `dream.trained_inputs.fetch` (when the platform provides it) warns about camera aspect
  or prompt drift in Start logs and `litearm doctor --model`; absent endpoint is skipped silently.
