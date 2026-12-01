#!/bin/bash
# SPDX-License-Identifier: MIT
# SGLang with its NIXL backend and 64-token pages: host memory as a
# cache (the default) and as a staging buffer only (buffer_only).
#   buf/      buffer_only at 12 GB: one user at a time, then 4, 6, 8/s
#   cache/    cache mode at small host pools, 4/s and 8/s
#   bufsize/  buffer_only at small host pools, 4/s and 8/s
# Usage: PKV_OUT=DIR run_sglang_hostmodes.sh
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
CONFIG=sglang-nixl64
BUF="--hicache-host-memory-mode buffer_only"
export PKV_SESSIONS=24 PKV_DISK_GB=60

mkdir -p "$R/buf/seq" "$R/cache" "$R/bufsize"
(
  export PKV_HOST_GB=12 PKV_SGLANG_EXTRA="$BUF"
  PKV_OUT=$R/buf/seq bash "$H/run_engines.sh" $CONFIG
  PKV_OUT=$R/buf/rate bash "$H/run_rate_blocks.sh" "4 6 8" 1 $CONFIG
)
(
  unset PKV_SGLANG_EXTRA
  PKV_OUT=$R/cache bash "$H/run_hostsize.sh" 4 "$CONFIG:3 $CONFIG:4 $CONFIG:6"
  PKV_OUT=$R/cache bash "$H/run_hostsize.sh" 8 "$CONFIG:4 $CONFIG:6"
)
(
  export PKV_SGLANG_EXTRA="$BUF"
  PKV_OUT=$R/bufsize bash "$H/run_hostsize.sh" 4 "$CONFIG:2 $CONFIG:3 $CONFIG:4"
  PKV_OUT=$R/bufsize bash "$H/run_hostsize.sh" 8 "$CONFIG:3 $CONFIG:4"
)
