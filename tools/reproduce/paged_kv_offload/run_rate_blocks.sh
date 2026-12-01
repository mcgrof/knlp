#!/bin/bash
# SPDX-License-Identifier: MIT
# Repeat blocks of the open-loop resume over several rates.
# Usage: PKV_OUT=DIR run_rate_blocks.sh "RATES" BLOCKS CONFIG...
RATES=$1; BLOCKS=$2; shift 2
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
for b in $(seq 1 "$BLOCKS"); do
  for r in $RATES; do
    # Rotate the order by block so no configuration always runs first.
    configs=("$@"); k=$(( (b - 1) % ${#configs[@]} ))
    order=("${configs[@]:$k}" "${configs[@]:0:$k}")
    PKV_OUT=$R/b$b-r$r PKV_RESUME_RATE=$r "$H/run_engines.sh" "${order[@]}"
  done
done
