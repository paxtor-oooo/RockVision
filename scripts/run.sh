#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="${1:-$PACKAGE_ROOT/config/app.conf}"
BUILD_ROOT="$PACKAGE_ROOT/demo_multhread_decode_infer_mulmodel/build-release"
[ -f "$CONFIG_FILE" ] || { echo "Config not found: $CONFIG_FILE" >&2; exit 1; }
[ -x "$BUILD_ROOT/myDemo" ] || { echo "Binary not found; run scripts/build.sh first" >&2; exit 1; }
set -a
. "$CONFIG_FILE"
set +a
: "${STREAM_COUNT:=4}"
: "${RTMP_URL:=off}"
: "${OPENCV_THREADS:=2}"
export OPENCV_THREADS
cd "$BUILD_ROOT"
if [ "$RTMP_URL" = "off" ]; then exec ./myDemo "$STREAM_COUNT" off; else exec ./myDemo "$STREAM_COUNT" "$RTMP_URL"; fi
