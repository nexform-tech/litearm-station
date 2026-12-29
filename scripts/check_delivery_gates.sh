#!/usr/bin/env bash
# Delivery gates for litearm-station (single-repo client core + hardware driver packages).
# Mirrors 交付物拆分与独立项目方案.md §六 CI/门禁清单 item 1 + item 2 + item 6.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0
fail_step() {
  echo "[gates] FAIL: $1" >&2
  fail=1
}

# 1. Core stays generic: no task/simulation specific terms in core src/.
if grep -rniE "pingpong|ball|bounce|right_grip|sim2real" src/ >/dev/null 2>&1; then
  grep -rniE "pingpong|ball|bounce|right_grip|sim2real" src/ >&2
  fail_step "forbidden task/simulation terms in core src/"
fi

# 2. Core references drivers statically (no entry-point discovery) and keeps the SDK out.
if grep -rnE "importlib\.metadata|importlib_metadata|entry_points\(|entry-points" src/ pyproject.toml packages/*/pyproject.toml >/dev/null 2>&1; then
  grep -rnE "importlib\.metadata|importlib_metadata|entry_points\(|entry-points" src/ pyproject.toml packages/*/pyproject.toml >&2
  fail_step "entry-point metadata discovery present (drivers are statically registered)"
fi
if grep -rnE "^(from|import) (litearm|litegrip)([ .]|$)" src/ >/dev/null 2>&1; then
  grep -rnE "^(from|import) (litearm|litegrip)([ .]|$)" src/ >&2
  fail_step "core src imports the LiteArm SDK directly"
fi

# 3. No cross-project path discovery or runtime references in core or driver packages.
if grep -rnE "find_project_dir|litearm-pingpong-sim2real|litearm-pingpong-research|litearm-sim-workstation|arm-upper-computer" \
    src/ pyproject.toml packages/*/pyproject.toml packages/*/src >/dev/null 2>&1; then
  grep -rnE "find_project_dir|litearm-pingpong-sim2real|litearm-pingpong-research|litearm-sim-workstation|arm-upper-computer" \
    src/ pyproject.toml packages/*/pyproject.toml packages/*/src >&2
  fail_step "cross-project path reference in src/, packages or pyproject"
fi

# 4. No task-level observation/action-adapter/policy extension mechanisms.
if grep -rnE "litearm_station\.(observations|action_adapters|policies)" src/ pyproject.toml packages >/dev/null 2>&1; then
  grep -rnE "litearm_station\.(observations|action_adapters|policies)" src/ pyproject.toml packages >&2
  fail_step "removed task-plugin extension mechanism referenced"
fi

# 5. Driver packages live in packages/ (monorepo), each with its own pyproject,
#    a bounded dependency on the core package, and a static registry entry in core.
subpackages=()
while IFS= read -r pyproject; do
  subpackages+=("$(dirname "$pyproject")")
done < <(find packages -mindepth 2 -maxdepth 2 -name pyproject.toml -not -path '*/.git/*' 2>/dev/null | sort)
if [ "${#subpackages[@]}" -eq 0 ]; then
  fail_step "no driver packages found under packages/"
fi
for pkg in "${subpackages[@]}"; do
  name="$(basename "$pkg")"
  case "$name" in
    litearm-driver-*) ;;
    *) fail_step "non-driver subpackage present: $name (only hardware drivers are shipped)" ;;
  esac
  if ! grep -qE 'litearm-station>=[0-9.]+,<[0-9.]+' "$pkg/pyproject.toml"; then
    fail_step "$name: missing bounded litearm-station>=x,<y dependency"
  fi
  if [ -d "$pkg/src/litearm" ] || [ -d "$pkg/src/litegrip" ]; then
    fail_step "$name: vendored LiteArm SDK source found (SDK comes from sdk/ submodules via make sdk)"
  fi
  module="${name//-/_}"
  if ! grep -q "\"$module:" src/litearm_station/drivers/__init__.py; then
    fail_step "$name: not statically registered in src/litearm_station/drivers/__init__.py"
  fi
done

# 5b. Real hardware driver stays free of simulation code/assets and never depends on the simulation driver.
real_pkg="packages/litearm-driver-litearm"
if grep -rniE "pingpong|ball|bounce|mujoco|right_grip|sim2real|litearm_driver_litearm_mujoco|litearm-driver-litearm-mujoco" \
    "$real_pkg/src" "$real_pkg/pyproject.toml" >/dev/null 2>&1; then
  grep -rniE "pingpong|ball|bounce|mujoco|right_grip|sim2real|litearm_driver_litearm_mujoco|litearm-driver-litearm-mujoco" \
    "$real_pkg/src" "$real_pkg/pyproject.toml" >&2
  fail_step "$real_pkg: simulation/task residue or reverse dependency found"
fi
if find "$real_pkg/src" -type d \( -name mjcf -o -name meshes \) -print | grep -q .; then
  fail_step "$real_pkg: simulation assets (mjcf/meshes) must live in the simulation driver package"
fi

# 5c. If the local-only simulation driver package is present, check it stays isolated.
#     It is gitignored and not committed (only kept on developer machines that need simulation).
sim_pkg="packages/litearm-driver-litearm-mujoco"
if [ -f "$sim_pkg/pyproject.toml" ]; then
  if ! grep -qE 'litearm-driver-litearm>=[0-9.]+,<[0-9.]+' "$sim_pkg/pyproject.toml"; then
    fail_step "$sim_pkg: missing bounded dependency on litearm-driver-litearm"
  fi
  if ! grep -q 'mujoco>=3' "$sim_pkg/pyproject.toml"; then
    fail_step "$sim_pkg: must declare the mujoco dependency"
  fi
  if ! grep -q '"mujoco": "litearm_driver_litearm_mujoco.cameras:create_mujoco_camera"' \
      src/litearm_station/cameras/registry.py; then
    fail_step "$sim_pkg: missing statically registered mujoco camera type"
  fi
fi

# 6. SDK submodules are declared in .gitmodules (pinned commits, installed via make sdk).
for sdk in litearm-python litegrip-python; do
  if ! grep -q "path = sdk/$sdk" .gitmodules 2>/dev/null; then
    fail_step "missing SDK submodule declaration: sdk/$sdk"
  fi
done

# 7. No weights, caches, egg-info, logs or local .env tracked in git (ignore pending deletions).
tracked_existing="$(git ls-files 2>/dev/null | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done || true)"
tracked_bad="$(printf '%s\n' "$tracked_existing" | grep -E '(^|/)(__pycache__|.*\.egg-info|\.pytest_cache|\.ruff_cache|\.mypy_cache)|\.pyc$|\.log$|(^|/)\.env$|\.(npz|pt|pth|onnx|ckpt|safetensors)$' || true)"
if [ -n "$tracked_bad" ]; then
  echo "$tracked_bad" >&2
  fail_step "forbidden files tracked in git"
fi

# 8. No generated residue on disk (skip .git, local dependency dirs and SDK submodules).
disk_bad="$(find . \( -name .git -o -name .venv -o -name node_modules -o -name sdk -o -path ./packages/litearm-driver-litearm-mujoco \) -prune -o \
  \( -name '__pycache__' -o -name '*.egg-info' -o -name '.pytest_cache' -o -name '.ruff_cache' -o -name '.mypy_cache' \
     -o -name '*.pyc' -o -name '*.log' -o -name '.env' \
     -o -name '*.npz' -o -name '*.pt' -o -name '*.pth' -o -name '*.onnx' -o -name '*.ckpt' -o -name '*.safetensors' \) \
  -print 2>/dev/null || true)"
if [ -n "$disk_bad" ]; then
  echo "$disk_bad" >&2
  fail_step "cache/log/weight/secret residue found in working tree"
fi

if [ "$fail" -ne 0 ]; then
  echo "[gates] litearm-station gates failed" >&2
  exit 1
fi
echo "[gates] litearm-station gates passed"
