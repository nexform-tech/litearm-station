#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "error: $PY not found (Python >= 3.10 required)" >&2
  exit 1
fi
"$PY" - <<'CHECK'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"error: Python >= 3.10 required, got {sys.version.split()[0]}")
CHECK

ARCH="$(uname -m)"
case "$ARCH" in
  aarch64|arm64) ;;
  *) echo "warning: this bundle targets Linux aarch64, detected $ARCH" >&2 ;;
esac

PYTAG="$("$PY" -c 'import sys; print(f"py{sys.version_info.major}{sys.version_info.minor}")')"

FIND=(--find-links wheels)
OFFLINE=0
if [ -d "wheelhouse/$PYTAG" ] && [ -n "$(ls -A "wheelhouse/$PYTAG" 2>/dev/null || true)" ]; then
  FIND+=(--find-links "wheelhouse/$PYTAG")
  OFFLINE=1
  echo "[install] using offline wheelhouse/wheelhouse/$PYTAG"
else
  echo "[install] no wheelhouse for $PYTAG; pip will fetch dependencies from the package index"
fi

"$PY" -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate

if [ "$OFFLINE" = "1" ]; then
  python -m pip install --no-index "${FIND[@]}" \
    "litearm-station[gui,assistant]" "litearm-driver-litearm[real]" \
    litearm-python litegrip-python
else
  python -m pip install "${FIND[@]}" \
    "litearm-station[gui,assistant]" "litearm-driver-litearm[real]" \
    litearm-python litegrip-python
fi

litearm --help >/dev/null
echo "[install] installed; available driver/camera plugins:"
litearm doctor --plugins || true
echo "[install] done. Run: source .venv/bin/activate"
