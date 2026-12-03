#!/bin/bash
# SPDX-License-Identifier: MIT
# What a system prompt that every conversation shares changes: how
# much the engine stores, how much a return reads from the drive, and
# the wait for the first token.
#
#   half-seq/   24 conversations of 9,000 words. The first 4,500 words
#               are one system prompt that all of them share. 12 GiB
#               of host memory. Each returns once, one user at a time.
#   half-r4/    the same at 4 returning users per second.
#   fifth-seq/  1,800 of 9,000 words are shared, one user at a time.
#   g6-seq/     six system prompts of 4,500 words in place of one.
#               Conversation s uses prompt s modulo 6, so four
#               conversations share each and two that follow each
#               other never share one. One user at a time.
#   g6-r4/      the same at 4 returning users per second.
#   g12-seq/    twelve system prompts, two conversations for each.
#
# In each part: LMCache and SGLang with NIXL, each with host memory as
# a cache (their defaults) and as a staging buffer only, and vLLM and
# MAX, whose host tier is a cache. run_ramcache.sh and
# run_documented.sh run the same six configurations with no shared
# prompt.
# Usage: PKV_OUT=DIR run_sharedprefix.sh [PART...]
# With no PART it runs half-seq, half-r4 and fifth-seq.
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
export PKV_DISK_GB=60 PKV_SESSIONS=24 PKV_HOST_GB=12
LMC_STAGE="--l2-store-policy skip_l1 --l2-prefetch-policy skip_l1"
SG_STAGE="--hicache-host-memory-mode buffer_only"

cells() {
  # cells OUTDIR
  local out=$1
  mkdir -p "$out/cache" "$out/staging"
  ( PKV_OUT=$out/cache bash "$H/run_engines.sh" lmcache-fsdirect sglang-nixl64 vllm-fs max-direct )
  ( export PKV_LMCACHE_EVICTION=noop PKV_LMCACHE_SERVER_EXTRA="$LMC_STAGE" PKV_SGLANG_EXTRA="$SG_STAGE"
    PKV_OUT=$out/staging bash "$H/run_engines.sh" lmcache-fsdirect sglang-nixl64 )
}

[ $# -eq 0 ] && set -- half-seq half-r4 fifth-seq
for part in "$@"; do
  case $part in
    half-seq)  ( export PKV_SHARED_WORDS=4500 PKV_FILLER_WORDS=4500; cells "$R/half-seq" ) ;;
    half-r4)   ( export PKV_SHARED_WORDS=4500 PKV_FILLER_WORDS=4500 PKV_RESUME_RATE=4; cells "$R/half-r4" ) ;;
    fifth-seq) ( export PKV_SHARED_WORDS=1800 PKV_FILLER_WORDS=7200; cells "$R/fifth-seq" ) ;;
    g6-seq)    ( export PKV_SHARED_WORDS=4500 PKV_FILLER_WORDS=4500 PKV_SHARED_GROUPS=6; cells "$R/g6-seq" ) ;;
    g6-r4)     ( export PKV_SHARED_WORDS=4500 PKV_FILLER_WORDS=4500 PKV_SHARED_GROUPS=6 PKV_RESUME_RATE=4; cells "$R/g6-r4" ) ;;
    g12-seq)   ( export PKV_SHARED_WORDS=4500 PKV_FILLER_WORDS=4500 PKV_SHARED_GROUPS=12; cells "$R/g12-seq" ) ;;
    *) echo "unknown part $part" >&2; exit 2 ;;
  esac
done
