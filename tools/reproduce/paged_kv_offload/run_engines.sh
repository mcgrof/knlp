#!/bin/bash
# SPDX-License-Identifier: MIT
# Several engine configurations, one after the other, on one GPU.
# Each one gets its own directory under PKV_OUT, and configs.txt there
# holds the exit status of each.
# Usage: PKV_OUT=DIR run_engines.sh CONFIG...
# PKV_ENGINE_SCRIPT=run_restart.sh selects the restart variant.
OUT=${PKV_OUT:?set PKV_OUT to the output directory of this run}
H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for config in "$@"; do
  "$H/${PKV_ENGINE_SCRIPT:-run_engine.sh}" "$config" "$OUT/$config"; echo "$config rc=$?" >> "$OUT/configs.txt"
  sleep 10
done
