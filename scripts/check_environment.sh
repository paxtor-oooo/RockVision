#!/usr/bin/env bash
set -u
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
failed=0
check_file() { if [ -e "$1" ]; then echo "[OK] $1"; else echo "[MISSING] $1"; failed=1; fi; }
check_cmd() { if command -v "$1" >/dev/null 2>&1; then echo "[OK] command $1"; else echo "[MISSING] command $1"; failed=1; fi; }
echo "Package: $PACKAGE_ROOT"
if [ "$(uname -m)" = "aarch64" ]; then echo "[OK] architecture aarch64"; else echo "[WARN] expected aarch64, found $(uname -m)"; fi
check_cmd cmake
check_cmd make
check_file "$PACKAGE_ROOT/demo_multhread_decode_infer_mulmodel/CMakeLists.txt"
check_file "$PACKAGE_ROOT/models/person_relu.rknn"
check_file "$PACKAGE_ROOT/models/helmet_relu.rknn"
check_file "$PACKAGE_ROOT/models/callplay_relu.rknn"
check_file "$PACKAGE_ROOT/models/coco_80_labels_list.txt"
check_file "$PACKAGE_ROOT/media/1.mp4"
check_file "$PACKAGE_ROOT/ffmpeg-lite/lib/libavcodec.so.60"
check_file "$PACKAGE_ROOT/mpp/lib/librockchip_mpp.so.1"
check_file "$PACKAGE_ROOT/rknn/lib/librknnrt.so"
check_file "$PACKAGE_ROOT/opencv4-1/include/opencv4/opencv2/core.hpp"
check_file /dev/mpp_service
check_file /dev/dri/renderD128
check_file /dev/rga
if id -nG 2>/dev/null | grep -qw video; then echo "[OK] user is in video group"; else echo "[WARN] user is not in video group"; fi
if id -nG 2>/dev/null | grep -qw render; then echo "[OK] user is in render group"; else echo "[WARN] user is not in render group"; fi
if [ "$failed" -ne 0 ]; then echo "Environment check failed"; exit 1; fi
echo "Environment check passed"
