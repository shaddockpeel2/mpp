#!/usr/bin/env bash
set -euo pipefail
cd /home/linaro/mpp/Release
export LD_LIBRARY_PATH="/home/linaro/mpp/Release:${LD_LIBRARY_PATH:-}"
exec ./MediaServer -c /home/linaro/mpp/Release/config.ini