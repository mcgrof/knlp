#!/bin/bash
# SPDX-License-Identifier: MIT
# Register, read, release cycles of a registered buffer, and a probe of
# a vectored read into a registered buffer. Read-only on the drive.
# The gpu kind needs the GPU.
#
# Usage: PKV_RAW_SPARE_SERIAL=SERIAL regcycle_run.sh SERIAL BY_ID OUTDIR
#   SERIAL  serial number of a spare drive that holds nothing of value
#   BY_ID   its /dev/disk/by-id path
# Needs sudo and the built regcycle and restore_bench beside this script.
set -u
SERIAL=$1; DEV=$2; OUT=$3
H=$(cd "$(dirname "$0")" && pwd)
GUARD=${GUARD:-$H/raw_nvme_guard.py}
[ "${PKV_RAW_SPARE_SERIAL:-}" = "$SERIAL" ] || {
  echo "refused: set PKV_RAW_SPARE_SERIAL to the serial of the spare drive; it must equal SERIAL" >&2; exit 1; }
echo "This script only reads $DEV. It does not overwrite it." >&2
umask 022
mkdir -p "$OUT"; cd "$OUT" || exit 1
sudo env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" python3 "$GUARD" "$SERIAL" > guard-before.json || { echo "FAIL guard" > status.txt; exit 1; }
{ date -u +%FT%TZ; uname -r; sha256sum "$H/regcycle" "$H/regcycle.c" "$H/restore_bench"; } > meta.txt
sudo dmesg > dmesg-before.txt
run() {  # retry an exclusive open that the previous process still holds
  for try in 1 2 3 4 5; do
    sleep 0.5
    sudo -n env "${ENVX[@]}" PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" HIP_VISIBLE_DEVICES=0 HSA_ENABLE_IPC_MODE_LEGACY=0 prlimit --memlock=unlimited:unlimited -- "$@" > cell.out 2> cell.err; rc=$?
    grep -q "errno=16" cell.err 2>/dev/null || break
  done
  cat cell.out >> "$LOG"; [ -s cell.err ] && { echo "== $*"; cat cell.err; } >> errors.txt
  echo "$* rc=$rc tries=$try" >> status.txt
}
ENVX=(X=1); LOG=regcycle.jsonl
for kind in heap gpu host; do
  for mib in 64 1024 2880; do
    run "$H/regcycle" $kind $((mib << 20)) $((2 << 20)) 200 "$DEV" "$SERIAL"
  done
done
ENVX=(RESTORE_PROBE_VEC=1 RESTORE_NO_VERIFY=1); LOG=vecprobe.jsonl
for kind in heap gpu host; do
  run "$H/restore_bench" $kind 65536 4 1509949440 3019898880 scattered 1 $((8 << 30)) "$DEV" "$SERIAL"
done
rm -f cell.out cell.err
sudo dmesg > dmesg-after.txt
diff dmesg-before.txt dmesg-after.txt > dmesg-delta.txt
sudo env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" python3 "$GUARD" "$SERIAL" > guard-after.json || echo "guard-after failed" >> status.txt
echo done >> status.txt
