#!/usr/bin/env bash
# Build an offline install bundle for litearm-station.
#
# The bundle contains local wheels plus a per-Python-version wheelhouse that includes the
# assistant extras (openai / openai-agents / sse-starlette and their dependencies), so a
# customer can extract the archive, run ./install.sh and use the GUI chat without any
# network access or pip downloads.
#
# Usage:
#   scripts/build_offline_bundle.sh <output-dir> <aarch64|x86_64> [pyver...]
# Example:
#   scripts/build_offline_bundle.sh release/litearm-station-0.1.0-linux-aarch64 aarch64 3.10 3.11 3.12
#
# Requires network (or a local PyPI mirror via PIP_INDEX_URL) on the build machine.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?output directory is required}"
ARCH="${2:?arch is required (aarch64 or x86_64)}"
shift 2
PYVERS=("$@")
if [ "${#PYVERS[@]}" -eq 0 ]; then
  PYVERS=(3.10 3.11 3.12)
fi

case "$ARCH" in
  aarch64|arm64) PLATFORM="manylinux2014_aarch64" ;;
  x86_64|amd64) PLATFORM="manylinux2014_x86_64" ;;
  *) echo "unsupported arch: $ARCH" >&2; exit 1 ;;
esac

PY="${PYTHON:-python3}"
mkdir -p "$OUT/wheels" "$OUT/wheelhouse"

echo "[bundle] building local wheels -> $OUT/wheels"
"$PY" -m pip wheel --no-deps --no-build-isolation -w "$OUT/wheels" \
  "$ROOT" \
  "$ROOT/packages/litearm-driver-litearm" \
  "$ROOT/sdk/litearm-python" \
  "$ROOT/sdk/litegrip-python"

for pyver in "${PYVERS[@]}"; do
  tag="py${pyver/./}"
  abi="cp${pyver/./}"
  dest="$OUT/wheelhouse/$tag"
  mkdir -p "$dest"
  echo "[bundle] downloading offline wheelhouse for $tag ($PLATFORM) -> $dest"
  # Try with the optional IK extra (Pinocchio local FK/IK for move_pose) first; if no
  # binary wheel exists for this platform/Python, fall back to the plain driver so the
  # bundle still installs (move_pose then reports pose_ik_unavailable at runtime).
  if ! "$PY" -m pip download \
    --only-binary=:all: \
    --platform "$PLATFORM" \
    --python-version "$pyver" \
    --implementation cp \
    --abi "$abi" \
    --find-links "$OUT/wheels" \
    --find-links "$dest" \
    --dest "$dest" \
    "litearm-station[gui,assistant]==0.1.0" \
    "litearm-driver-litearm[real,ik]==0.1.0" \
    "litearm-python==2.5.0" \
    "litegrip-python==0.0.0"; then
    echo "[bundle] warning: IK extra unavailable for $tag/$PLATFORM; bundling without Pinocchio (move_pose will report pose_ik_unavailable)" >&2
    "$PY" -m pip download \
      --only-binary=:all: \
      --platform "$PLATFORM" \
      --python-version "$pyver" \
      --implementation cp \
      --abi "$abi" \
      --find-links "$OUT/wheels" \
      --find-links "$dest" \
      --dest "$dest" \
      "litearm-station[gui,assistant]==0.1.0" \
      "litearm-driver-litearm[real]==0.1.0" \
      "litearm-python==2.5.0" \
      "litegrip-python==0.0.0"
  fi
done

cp "$ROOT/scripts/install_offline_bundle.sh" "$OUT/install.sh"
chmod +x "$OUT/install.sh"
echo "[bundle] done. Contents:"
du -sh "$OUT" "$OUT"/wheels "$OUT"/wheelhouse/* 2>/dev/null || true
