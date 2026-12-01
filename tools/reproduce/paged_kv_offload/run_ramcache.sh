#!/bin/bash
# SPDX-License-Identifier: MIT
# What a host memory tier that keeps copies gains when a conversation
# returns more than once, against a tier that only stages.
#
#   fit/      8 conversations (11 GiB of KV) and 16 GiB of host memory:
#             the whole working set fits. Each conversation returns
#             three times, one user at a time.
#   hot-seq/  24 conversations (33 GiB) and 12 GiB of host memory: the
#             working set is three times the tier. Three conversations
#             return seven times each and the other 21 once, one user
#             at a time.
#   hot-r4/   the same visit order at 4 returning users per second.
#
# In each part: LMCache and SGLang with NIXL, each with host memory as
# a cache (their defaults) and as a staging buffer only, and vLLM and
# MAX, whose host tier is a cache.
# Usage: PKV_OUT=DIR run_ramcache.sh [PART...]   (default: hot-seq hot-r4 fit)
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
export PKV_DISK_GB=60
LMC_STAGE="--l2-store-policy skip_l1 --l2-prefetch-policy skip_l1"
SG_STAGE="--hicache-host-memory-mode buffer_only"

FIT_ORDER=$(python3 -c 'print(",".join(str(s) for _ in range(3) for s in range(8)))')
# cold session, then a hot one: 21 cold sessions once, 3 hot ones 7 times
HOT_ORDER=$(python3 -c 'print(",".join(f"{3+k},{k%3}" for k in range(21)))')

cells() {
  # cells OUTDIR
  local out=$1
  mkdir -p "$out/cache" "$out/staging"
  ( PKV_OUT=$out/cache bash "$H/run_engines.sh" lmcache-fsdirect sglang-nixl64 vllm-fs max-direct )
  ( export PKV_LMCACHE_EVICTION=noop PKV_LMCACHE_SERVER_EXTRA="$LMC_STAGE" PKV_SGLANG_EXTRA="$SG_STAGE"
    PKV_OUT=$out/staging bash "$H/run_engines.sh" lmcache-fsdirect sglang-nixl64 )
}

[ $# -eq 0 ] && set -- hot-seq hot-r4 fit
for part in "$@"; do
  case $part in
    fit)     ( export PKV_SESSIONS=8 PKV_HOST_GB=16 PKV_RESUME_ORDER=$FIT_ORDER; cells "$R/fit" ) ;;
    hot-seq) ( export PKV_SESSIONS=24 PKV_HOST_GB=12 PKV_RESUME_ORDER=$HOT_ORDER; cells "$R/hot-seq" ) ;;
    hot-r4)  ( export PKV_SESSIONS=24 PKV_HOST_GB=12 PKV_RESUME_ORDER=$HOT_ORDER PKV_RESUME_RATE=4; cells "$R/hot-r4" ) ;;
  esac
done
