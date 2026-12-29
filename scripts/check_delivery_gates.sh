#!/usr/bin/env bash
# Delivery gates for litearm-station (client core).
# Mirrors 交付物拆分与独立项目方案.md §六 CI/门禁清单 item 1 + item 6.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0
fail_step() {
  echo "[gates] FAIL: $1" >&2
  fail=1
}

# 1. Core stays generic: no task/model/simulation specific terms in src/.
if grep -rniE "pingpong|ball|bounce|mujoco|right_grip|sim2real" src/ >/dev/null 2>&1; then
  grep -rniE "pingpong|ball|bounce|mujoco|right_grip|sim2real" src/ >&2
  fail_step "forbidden task/simulation terms in src/"
fi

# 2. No cross-project path discovery or runtime references.
if grep -rnE "find_project_dir|litearm-pingpong-sim2real|litearm-pingpong-research|litearm-sim-workstation|arm-upper-computer" src/ pyproject.toml >/dev/null 2>&1; then
  grep -rnE "find_project_dir|litearm-pingpong-sim2real|litearm-pingpong-research|litearm-sim-workstation|arm-upper-computer" src/ pyproject.toml >&2
  fail_step "cross-project path reference in src/ or pyproject.toml"
fi

# 3. No task-level observation/action-adapter/policy extension mechanisms or entry points.
if grep -rnE "litearm_station\.(observations|action_adapters|policies)" src/ pyproject.toml >/dev/null 2>&1; then
  grep -rnE "litearm_station\.(observations|action_adapters|policies)" src/ pyproject.toml >&2
  fail_step "removed task-plugin extension mechanism / entry point present"
fi

# 4. Repo only ships the core package (plugins live in litearm-plugins and are not vendored here).
if [ -d packages ] && [ -n "$(ls -A packages 2>/dev/null)" ]; then
  fail_step "packages/ must be absent or empty (plugins live in litearm-plugins)"
fi

# 5. No weights, caches, egg-info, logs or local .env tracked in git (ignore pending deletions).
tracked_existing="$(git ls-files 2>/dev/null | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done || true)"
tracked_bad="$(printf '%s\n' "$tracked_existing" | grep -E '(^|/)(__pycache__|.*\.egg-info|\.pytest_cache|\.ruff_cache|\.mypy_cache)|\.pyc$|\.log$|(^|/)\.env$|\.(npz|pt|pth|onnx|ckpt|safetensors)$' || true)"
if [ -n "$tracked_bad" ]; then
  echo "$tracked_bad" >&2
  fail_step "forbidden files tracked in git"
fi

# 6. No generated residue on disk (outside local dependency dirs).
disk_bad="$(find . \( -name .git -o -name .venv -o -name node_modules \) -prune -o \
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
