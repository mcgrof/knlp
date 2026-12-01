#!/bin/bash
# SPDX-License-Identifier: MIT
# vLLM's own page-size choices, one at a time, with nothing else
# changed: the GPU block size and the number of blocks per stored unit.
# One returning user at a time, then one open-loop rate.
# Usage: PKV_OUT=DIR run_vllm_pages.sh RATE
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
RATE=$1
export PKV_SESSIONS=24 PKV_DISK_GB=60 PKV_HOST_GB=12
cell() {  # NAME BLOCK_ARGS CFG_EXTRA
  mkdir -p "$R/$1"
  PKV_VLLM_ARGS="$2" PKV_VLLM_CFG_EXTRA="$3" PKV_OUT=$R/$1/seq bash "$H/run_engines.sh" vllm-fs
  PKV_VLLM_ARGS="$2" PKV_VLLM_CFG_EXTRA="$3" PKV_OUT=$R/$1/r$RATE PKV_RESUME_RATE=$RATE bash "$H/run_engines.sh" vllm-fs
}
cell page16-unit16  "--block-size 16" ""
cell page16-unit64  "--block-size 16" '"blocks_per_chunk":4'
cell page16-unit256 "--block-size 16" '"blocks_per_chunk":16'
cell page64-unit256 ""                '"blocks_per_chunk":4'
cell page64-unit64  ""                ""
