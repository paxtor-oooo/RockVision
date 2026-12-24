#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="$PACKAGE_ROOT/demo_multhread_decode_infer_mulmodel/build-release"
command -v cmake >/dev/null || { echo "cmake is required" >&2; exit 1; }
command -v make >/dev/null || { echo "make is required" >&2; exit 1; }
mkdir -p "$BUILD_ROOT"
cd "$BUILD_ROOT"
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"${BUILD_JOBS:-$(nproc)}"
echo "Built: $BUILD_ROOT/myDemo"
