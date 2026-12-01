#!/bin/bash
# SPDX-License-Identifier: MIT
# How much host memory each engine needs in front of the drive to hold
# a given arrival rate. One open-loop resume cell for each pair of a
# configuration and a host tier size in GiB.
# Usage: PKV_OUT=DIR run_hostsize.sh RATE "CONFIG:GB CONFIG:GB ..."
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
RATE=$1
export PKV_SESSIONS=24 PKV_DISK_GB=60
mkdir -p "$R"
for cell in $2; do
  config=${cell%%:*}; gb=${cell##*:}
  avail=$(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo)
  if [ "$avail" -lt $((gb + 12)) ]; then
    echo "$cell skipped: ${avail} GiB available" >> "$R/skipped.txt"; continue
  fi
  PKV_OUT=$R/h$gb-r$RATE PKV_HOST_GB=$gb PKV_RESUME_RATE=$RATE bash "$H/run_engines.sh" "$config"
done
