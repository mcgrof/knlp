#!/bin/bash
# SPDX-License-Identifier: MIT
# Each engine at the settings its own documentation recommends or shows,
# 12 GiB host tier: one returning user at a time, then open-loop rates.
# Usage: PKV_OUT=DIR run_documented.sh "RATES" BLOCKS
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
export PKV_SESSIONS=24 PKV_DISK_GB=60 PKV_HOST_GB=12
# MAX: two host-to-GPU copy lanes (the setting its source documents for
# overlapping restores). vLLM: the thread counts of its documentation
# example. LMCache: the native file adapter with direct I/O. SGLang: the
# NIXL backend with the POSIX plugin and io_uring, 64-token pages.
export PKV_MAX_CONN_EXTRA="\"num_h2d_onload_lanes\":2"
export PKV_VLLM_FS_EXTRA="\"n_read_threads\":32,\"n_write_threads\":16"
CONFIGS="max-direct vllm-fs sglang-nixl64 lmcache-fsnative"
mkdir -p "$R/seq"
PKV_OUT=$R/seq bash "$H/run_engines.sh" $CONFIGS
PKV_OUT=$R/rate bash "$H/run_rate_blocks.sh" "$1" "$2" $CONFIGS
