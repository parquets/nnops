#!/usr/bin/env bash
# Push and run the Hexagon eltwise test on an adb-connected device.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${NNOPS_HEXAGON_BUILD_DIR:-${ROOT}/build-hexagon}"
DEVICE_DIR="/data/local/tmp/nnops_hexagon"
BIN="$BUILD/tests/test_eltwise_hexagon"

if [ ! -f "$BIN" ]; then
    echo "ERROR: $BIN not found; run scripts/build_hexagon.sh first" >&2
    exit 1
fi
shopt -s nullglob
DSPS=("$BUILD"/src/libnnops-htp-*.so)
if [ "${#DSPS[@]}" -eq 0 ]; then
    echo "ERROR: no libnnops-htp-*.so under $BUILD/src" >&2
    exit 1
fi

adb wait-for-device
adb shell "mkdir -p $DEVICE_DIR"
adb push "$BIN" "$DEVICE_DIR/"
for f in "${DSPS[@]}"; do
    adb push "$f" "$DEVICE_DIR/"
done
# Drop the FARF mask so DSP ERROR/HIGH logs reach logcat.
printf '0x1f' > "$BUILD/test_eltwise_hexagon.farf"
adb push "$BUILD/test_eltwise_hexagon.farf" "$DEVICE_DIR/"

set +e
adb shell "cd $DEVICE_DIR && chmod +x test_eltwise_hexagon && LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. ./test_eltwise_hexagon"
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
    echo "--- recent adsprpc logcat ---"
    adb logcat -d -s adsprpc | tail -60 || true
fi
exit "$rc"
