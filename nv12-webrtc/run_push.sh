#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="/home/linaro/mpp/Release:${LD_LIBRARY_PATH:-}"
./nv12_mpp_zlm_push \
  --input input_1080p.nv12 \
  --width 1920 \
  --height 1080 \
  --fps 25 \
  --bps 4000000 \
  --dump input_1080p.h264 \
  --push-url rtsp://10.162.27.167:8554/live/nv12_1080p