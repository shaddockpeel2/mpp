#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O2 -Wall -Wextra \
  -I.. \
  -I../inc \
  -I../osal/inc \
  -I../mpp/inc \
  -I../mpp/base/inc \
  -I/home/linaro/safehat/cpp/include \
  "rtsp_mpp_decode_test.cpp" \
  -o "rtsp_mpp_decode_test" \
  $(pkg-config --cflags --libs gstreamer-1.0 gstreamer-app-1.0 opencv4 rockchip_mpp) \
  -lrga -lrknnrt -lpthread