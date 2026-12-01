#!/bin/bash
# SPDX-License-Identifier: MIT
# One returning user at a time while a second stream of large direct
# reads runs on the same drive, as a weight or expert-pool load does.
# Each engine runs once without the second stream and once with it.
# Usage: PKV_OUT=DIR run_contend.sh "BG_DEPTHS" CONFIG...
# BG_DEPTHS lists how many reads the second stream keeps in flight;
# 0 is the run without it.
H=$(cd "$(dirname "$0")" && pwd)
R=${PKV_OUT:?set PKV_OUT to the output directory of this run}
ROOT=${PKV_ROOT:?set PKV_ROOT to the work directory on the drive under test}
DEPTHS=$1; shift
export PKV_SESSIONS=${PKV_SESSIONS:-24} PKV_DISK_GB=60 PKV_HOST_GB=${PKV_HOST_GB:-12}
mkdir -p "$R"
# The file the second stream reads: 16 GiB of random data, written once.
if [ ! -f "$ROOT/bgread.bin" ]; then
  fio --name=mk --filename="$ROOT/bgread.bin" --direct=1 --rw=write --bs=16m --size=16g \
      --refill_buffers --ioengine=io_uring --iodepth=4 --output-format=json > "$R/bgfile_fio.json" 2>&1
  sync
fi
for qd in $DEPTHS; do
  if [ "$qd" = 0 ]; then
    PKV_OUT=$R/bg0 bash "$H/run_engines.sh" "$@"
  else
    PKV_BG_READ_QD=$qd PKV_OUT=$R/bg$qd bash "$H/run_engines.sh" "$@"
  fi
done
rm -f "$ROOT/bgread.bin"
