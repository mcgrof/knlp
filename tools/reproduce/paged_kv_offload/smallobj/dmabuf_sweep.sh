#!/bin/bash
# SPDX-License-Identifier: MIT
# Object-size and queue-depth sweep on one raw spare NVMe namespace
# with registered io_uring buffers of three kinds: GPU memory exported
# as a dma-buf, a system-heap dma-buf, and an ordinary host buffer.
# The gpu kind needs the GPU.
#
# WARNING: this script overwrites the first WIN_GIB GiB of the drive.
# The window is saved first, filled with random data and restored and
# verified at the end, as in classic_sweep.sh.
#
# Usage: PKV_RAW_SPARE_SERIAL=SERIAL dmabuf_sweep.sh SERIAL BY_ID OUTDIR
#   SERIAL  serial number of a spare drive that holds nothing of value
#   BY_ID   its /dev/disk/by-id path
#   OUTDIR  output directory, with WIN_GIB GiB free for the saved window
# Needs sudo, fio and the built dmabuf_qd beside this script.
set -u
SERIAL=$1; DEV=$2; OUT=$3
H=$(cd "$(dirname "$0")" && pwd)
GUARD=${GUARD:-$H/raw_nvme_guard.py}
WIN_GIB=${WIN_GIB:-32}
SIZES=${SIZES:-"65536 147456 262144 1048576 2097152 8388608 9437184 18874368 33554432 37748736"}
DEPTHS=${DEPTHS:-"1 4 16 64"}
PATTERNS=${PATTERNS:-"read write rw"}
KINDS=${KINDS:-"gpu host heap"}
READ_S=${READ_S:-5}
# PAUSE_S: pause after each read cell. A kernel that releases dma-buf
# I/O contexts asynchronously can still hold the device when the next
# cell opens it exclusively.
WRITE_CAP=${WRITE_CAP:-2147483648}
[ "${PKV_RAW_SPARE_SERIAL:-}" = "$SERIAL" ] || {
  echo "refused: set PKV_RAW_SPARE_SERIAL to the serial of the spare drive; it must equal SERIAL" >&2; exit 1; }
echo "WARNING: this sweep overwrites the first $WIN_GIB GiB of $DEV. It saves them in $OUT first, and writes them back and verifies them at the end." >&2
umask 022
mkdir -p "$OUT"; cd "$OUT" || exit 1
fail() { echo "FAIL $*" | tee -a status.txt; exit 1; }

sudo env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" python3 "$GUARD" "$SERIAL" > guard-before.json || fail guard
[ "$(readlink -f "$DEV")" = "$(python3 -c 'import json;print(json.load(open("guard-before.json"))["device"])')" ] || fail identity
NODE=$(basename "$(readlink -f "$DEV")")
{
  date -u +%FT%TZ; uname -r; sha256sum "$H/dmabuf_qd" "$H/dmabuf_qd.c"
  for f in max_hw_sectors_kb max_sectors_kb max_segments logical_block_size physical_block_size write_cache nr_requests scheduler max_hw_dmabuf_sectors_kb; do
    echo "queue/$f=$(cat /sys/block/$NODE/queue/$f 2>&1)"
  done
  echo "link=$(cat /sys/block/$NODE/device/device/current_link_speed) x$(cat /sys/block/$NODE/device/device/current_link_width)"
  echo "window_gib=$WIN_GIB sizes=$SIZES depths=$DEPTHS patterns=$PATTERNS kinds=$KINDS read_s=$READ_S write_cap=$WRITE_CAP"
} > meta.txt
sudo dmesg > dmesg-before.txt

echo "backup" >> status.txt
sudo dd if="$DEV" of=window-before.bin bs=16M count=$((WIN_GIB * 64)) iflag=direct status=none || fail backup
sudo chown "$(id -un)" window-before.bin
sha256sum window-before.bin | cut -c1-64 > window-before.sha256

# fio writes its file name into its JSON output. The kernel name keeps
# the model and serial of the by-id path out of that file.
echo "fill" >> status.txt
sudo fio --name=fill --filename="/dev/$NODE" --direct=1 --ioengine=io_uring --rw=write --bs=1m \
  --iodepth=16 --size=${WIN_GIB}g --refill_buffers --output-format=json > fill.json || fail fill
sleep 20

WIN=$((WIN_GIB << 30))
for pat in $PATTERNS; do
  for bs in $SIZES; do
    for qd in $DEPTHS; do
      for kind in $KINDS; do
        cell=$kind-$pat-$bs-qd$qd
        cap=0; [ $pat != read ] && cap=$WRITE_CAP
        secs=$READ_S; [ $pat != read ] && secs=10
        cat /sys/block/$NODE/stat > $cell.stat0
        sudo -n env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" HIP_VISIBLE_DEVICES=0 HSA_ENABLE_IPC_MODE_LEGACY=0 prlimit --memlock=unlimited:unlimited -- "$H/dmabuf_qd" $kind $pat $bs $qd $WIN $secs $cap "$DEV" "$SERIAL" \
          >> cells.jsonl 2> $cell.err; rc=$?
        cat /sys/block/$NODE/stat > $cell.stat1
        echo "cell $cell rc=$rc" >> status.txt
        [ -s $cell.err ] || rm -f $cell.err
        [ $pat != read ] && sleep 3
        [ $pat = read ] && [ "${PAUSE_S:-0}" != 0 ] && sleep "$PAUSE_S"
      done
    done
  done
done

echo "restore" >> status.txt
sudo dd if=window-before.bin of="$DEV" bs=16M oflag=direct conv=fsync status=none || fail restore
sudo dd if="$DEV" bs=16M count=$((WIN_GIB * 64)) iflag=direct status=none | sha256sum | cut -c1-64 > window-after.sha256
if cmp -s window-before.sha256 window-after.sha256; then
  echo "restored_and_verified" >> status.txt; rm -f window-before.bin
else
  fail "restore verify; backup kept"
fi
sudo dmesg > dmesg-after.txt
diff dmesg-before.txt dmesg-after.txt > dmesg-delta.txt
sudo env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" python3 "$GUARD" "$SERIAL" > guard-after.json || echo "guard-after failed" >> status.txt
echo "done" >> status.txt
