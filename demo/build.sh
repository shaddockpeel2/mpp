#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
cmake -S . -B build
cmake --build build -j"$(nproc)"

echo "built: $(pwd)/build/mask_rknn_image_demo"