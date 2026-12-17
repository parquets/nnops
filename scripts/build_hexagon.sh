#!/usr/bin/env bash
# Build nnops for Android aarch64 with the Hexagon backend enabled.
#
# Env overrides:
#   HEXAGON_SDK_ROOT      Hexagon SDK path (default: hexagon-tutorial tools copy)
#   ANDROID_NDK_HOME      Android NDK path (default: ~/android-sdk/ndk/android-ndk-r27c)
#   HEXAGON_ARCHS         DSP architectures, e.g. "v81" or "v75;v81" (default: v81)
#   NNOPS_HEXAGON_BUILD_DIR  CMake build dir (default: <repo>/build-hexagon)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${HEXAGON_SDK_ROOT:-${HOME}/git/hexagon-tutorial/tools/hexagon-sdk}"
NDK="${ANDROID_NDK_HOME:-${HOME}/android-sdk/ndk/android-ndk-r27c}"
ARCHS="${HEXAGON_ARCHS:-v81}"
BUILD="${NNOPS_HEXAGON_BUILD_DIR:-${ROOT}/build-hexagon}"

if [ ! -d "$SDK" ]; then
    echo "ERROR: Hexagon SDK not found: $SDK" >&2
    exit 1
fi
if [ ! -f "$NDK/build/cmake/android.toolchain.cmake" ]; then
    echo "ERROR: Android NDK not found: $NDK" >&2
    exit 1
fi

cmake -S "$ROOT" -B "$BUILD" \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-28 \
    -DCMAKE_BUILD_TYPE=Release \
    -DNNOPS_BUILD_HEXAGON=ON \
    -DHEXAGON_SDK_ROOT="$SDK" \
    -DHEXAGON_ARCHS="$ARCHS" \
    -DNNOPS_BUILD_TESTS=ON \
    -DNNOPS_BUILD_BENCHMARKS=OFF \
    -DNNOPS_BUILD_MODELS=OFF

cmake --build "$BUILD" --target test_eltwise_hexagon -j"$(nproc)"
echo "Built: $BUILD/tests/test_eltwise_hexagon"
ls -1 "$BUILD"/src/libnnops-htp-*.so 2>/dev/null || true
