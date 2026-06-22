#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rm -rf build
cmake -S . -B build
cmake --build build -j"$(nproc)"
cp build/nv12_mpp_zlm_push ./nv12_mpp_zlm_push.new
mv -f ./nv12_mpp_zlm_push.new ./nv12_mpp_zlm_push