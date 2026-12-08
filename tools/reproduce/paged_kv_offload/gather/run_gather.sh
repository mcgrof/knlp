#!/bin/bash
# SPDX-License-Identifier: MIT
# Copy-step tests for the engines on one GPU. No model runs and no
# drive is used. Each test runs in the Python environment of the engine
# it calls.
# Usage: PKV_OUT=DIR run_gather.sh [TEST...]   (default: reference vllm sglang lmcache)
# Environment: PKV_ENV_VLLM for reference and vllm, PKV_ENV_SGLANG for
# sglang, PKV_ENV_LMCACHE for lmcache: the prefix of the Python
# environment that holds the engine. Only those of the tests named are
# needed.
# GATHER_SEED sets the scattered pages of every test. The lmcache test
# also reads GATHER_LMCACHE_TESTS, GATHER_LMCACHE_CASES,
# GATHER_DISPATCH_CELLS and GATHER_SEEDS; bench_lmcache.py describes
# them. The sglang test also reads GATHER_SEEDS, GATHER_SGLANG_COMBOS,
# GATHER_CELL_BUDGET_S and GATHER_PROFILE_PAGES; bench_sglang.py
# describes them. GATHER_PATTERNS and GATHER_CLUSTER_PAGES set the
# page placements; gcommon.py describes them.
set -u
OUT=${PKV_OUT:?set PKV_OUT to the output directory of this run}
H=$(cd "$(dirname "$0")" && pwd)
env_of() {  # env_of TEST: print the environment prefix of a test
  local var
  case $1 in
    reference|vllm) var=PKV_ENV_VLLM ;;
    sglang)         var=PKV_ENV_SGLANG ;;
    lmcache)        var=PKV_ENV_LMCACHE ;;
    *) echo "run_gather.sh: unknown test $1" >&2; return 2 ;;
  esac
  [ -n "${!var:-}" ] || { echo "run_gather.sh: set $var (the Python environment for the $1 test)" >&2; return 2; }
  echo "${!var}"
}
declare -A SCRIPTS=(
  [reference]=bench_block.py [vllm]=bench_vllm.py
  [sglang]=bench_sglang.py [lmcache]=bench_lmcache.py
)
[ $# -eq 0 ] && set -- reference vllm sglang lmcache
for t in "$@"; do env_of "$t" > /dev/null || exit 2; done
mkdir -p "$OUT"
{
  date -u +%FT%TZ; uname -r
  nvidia-smi --query-gpu=name,memory.total,memory.used,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader
  nvidia-smi --query-gpu=driver_version --format=csv,noheader
  free -g | sed -n 2p
  sha256sum "$H"/*.py
} > "$OUT/meta.txt"
# GATHER_CELLS_<test> replaces that test's list of page sizes.
env | grep '^GATHER_' | sort >> "$OUT/meta.txt"
for t in "$@"; do
  cells="GATHER_CELLS_$t"
  GATHER_CELLS="${!cells:-}" "$(env_of "$t")/bin/python" "$H/${SCRIPTS[$t]}" > "$OUT/$t.jsonl" 2> "$OUT/$t.err"
  echo "$t rc=$?" >> "$OUT/status.txt"
done
