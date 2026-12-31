#!/usr/bin/env bash
# Build the self-contained Linux x86_64 single-file `litearm` executable.
#
# Includes the GUI, Live View and Assistant extras (openai / openai-agents /
# sse-starlette) plus the LiteArm driver and SDK with the optional IK extra
# (Pinocchio local FK/IK for move_pose; scipy is kept because the robotics extra needs it),
# so a customer only needs to extract
# the archive, fill in the platform API key and bind the device.
#
# Usage: scripts/build_singlefile_binary.sh [output-dir]
# Requires: Python 3.10+, Node/pnpm (only if ui/dist changed), network for pip/PyPI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/release/litearm-station-0.1.0-linux-x86_64-binary}"
PY="${PYTHON:-python3}"

# 1) Install the package with every optional extra needed by the machine image.
"$PY" -m pip install -e "$ROOT[gui,assistant,live]" \
  -e "$ROOT/packages/litearm-driver-litearm[real,ik]" \
  "$ROOT/sdk/litearm-python" "$ROOT/sdk/litegrip-python"

# Optional on-demand perception plugins, e.g. EXTRA_PLUGINS="litearm-observer-ball".
EXTRA_ARGS=()
for plugin in ${EXTRA_PLUGINS:-}; do
  EXTRA_ARGS+=(--collect-all "${plugin}")
done

# 2) Build the single-file executable.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
"$PY" -m PyInstaller --noconfirm --clean --onefile --name litearm \
  --distpath "$WORK/dist" --workpath "$WORK/build" --specpath "$WORK" \
  --collect-all litearm_station \
  --collect-all litearm_driver_litearm \
  --collect-all litearm \
  --collect-all pinocchio --collect-submodules pinocchio \
  --collect-all litegrip \
  --collect-submodules dream \
  --collect-submodules shared \
  --collect-all fastapi --collect-all starlette --collect-all anyio \
  --collect-all uvicorn --collect-all sse_starlette \
  --collect-all pydantic --collect-all pydantic_core \
  --collect-submodules openai --collect-data agents --collect-submodules agents \
  --collect-all yaml \
  --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide2 --exclude-module PySide6 \
  --exclude-module matplotlib --exclude-module pandas --exclude-module pyarrow \
  --exclude-module IPython --exclude-module jedi --exclude-module gi --exclude-module tkinter \
  --exclude-module torch --exclude-module tensorflow --exclude-module sympy \
  --exclude-module sklearn --exclude-module skimage --exclude-module pytest \
  --copy-metadata litearm-station \
  --copy-metadata litearm-driver-litearm \
  --copy-metadata litearm-python \
  --copy-metadata litegrip-python \
  --copy-metadata dreamlabs-client \
  --copy-metadata sse-starlette \
  --copy-metadata openai \
  --copy-metadata openai-agents \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  "$ROOT/scripts/pyinstaller_entry.py"

mkdir -p "$OUT"
cp "$WORK/dist/litearm" "$OUT/litearm"
chmod +x "$OUT/litearm"
cp "$ROOT/release/litearm-station-0.1.0-linux-x86_64-binary/litearm-gui.sh" "$OUT/litearm-gui.sh" 2>/dev/null || true
cp "$ROOT/LICENSE" "$OUT/LICENSE" 2>/dev/null || true
ls -lh "$OUT/litearm"
