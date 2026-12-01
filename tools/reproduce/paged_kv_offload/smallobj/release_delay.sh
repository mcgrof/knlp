#!/bin/bash
# SPDX-License-Identifier: MIT
# After a cell exits, measure how long the raw namespace refuses an
# exclusive open. Read-only on the device. The gpu kind needs the GPU.
#
# Usage: PKV_RAW_SPARE_SERIAL=SERIAL release_delay.sh SERIAL BY_ID OUTFILE
#   SERIAL  serial number of a spare drive that holds nothing of value
#   BY_ID   its /dev/disk/by-id path
# Needs sudo and the built dmabuf_qd beside this script.
set -u
SERIAL=$1; DEV=$2; OUT=$3
H=$(cd "$(dirname "$0")" && pwd)
GUARD=${GUARD:-$H/raw_nvme_guard.py}
[ "${PKV_RAW_SPARE_SERIAL:-}" = "$SERIAL" ] || {
  echo "refused: set PKV_RAW_SPARE_SERIAL to the serial of the spare drive; it must equal SERIAL" >&2; exit 1; }
echo "This script only reads $DEV. It does not overwrite it." >&2
sudo env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" python3 "$GUARD" "$SERIAL" > /dev/null || { echo "FAIL guard" > "$OUT"; exit 1; }
{ date -u +%FT%TZ; uname -r; } > "$OUT"
for rep in 1 2 3 4 5; do
  for kind in heap gpu host; do
    sudo -n env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" HIP_VISIBLE_DEVICES=0 HSA_ENABLE_IPC_MODE_LEGACY=0 prlimit --memlock=unlimited:unlimited -- \
      "$H/dmabuf_qd" $kind read 9437184 4 $((32 << 30)) 2 0 "$DEV" "$SERIAL" > /dev/null 2>&1; rc=$?
    sudo python3 - "$DEV" "$kind" "$rc" >> "$OUT" <<'PY'
import os, sys, time
dev, kind, rc = sys.argv[1:4]
t0 = time.monotonic(); busy = 0
while True:
    try:
        fd = os.open(dev, os.O_RDONLY | os.O_EXCL)
        os.close(fd)
        break
    except OSError as e:
        if e.errno != 16 or time.monotonic() - t0 > 30:
            print(f"kind={kind} cell_rc={rc} error={e.errno}"); sys.exit(0)
        busy += 1
        time.sleep(0.001)
print(f"kind={kind} cell_rc={rc} busy_polls={busy} free_after_ms={(time.monotonic() - t0) * 1e3:.1f}")
PY
    sleep 2
  done
done
