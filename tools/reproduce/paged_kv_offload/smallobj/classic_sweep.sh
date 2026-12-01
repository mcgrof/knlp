#!/bin/bash
# SPDX-License-Identifier: MIT
# Object-size and queue-depth sweep on one raw spare NVMe namespace
# with ordinary direct I/O (io_uring, host buffers). No GPU.
#
# WARNING: this script overwrites the first WIN_GIB GiB of the drive.
# Each cell reads or writes whole objects of one size at random
# aligned offsets inside a fixed window, at one queue depth. The
# window is saved first, filled with random data so that reads reach
# the flash, and restored and verified at the end.
#
# Usage: PKV_RAW_SPARE_SERIAL=SERIAL classic_sweep.sh SERIAL BY_ID OUTDIR
#   SERIAL  serial number of a spare drive that holds nothing of value
#   BY_ID   its /dev/disk/by-id path
#   OUTDIR  output directory, with WIN_GIB GiB free for the saved window
# Needs sudo and fio.
set -u
SERIAL=$1; DEV=$2; OUT=$3
H=$(cd "$(dirname "$0")" && pwd)
GUARD=${GUARD:-$H/raw_nvme_guard.py}
WIN_GIB=${WIN_GIB:-32}
SIZES=${SIZES:-"64k 144k 256k 1m 2m 8m 9m 18m 32m 36m"}
DEPTHS=${DEPTHS:-"1 4 16 64"}
PATTERNS=${PATTERNS:-"randread randwrite randrw"}
READ_S=${READ_S:-6}
WRITE_CAP=${WRITE_CAP:-4g}
[ "${PKV_RAW_SPARE_SERIAL:-}" = "$SERIAL" ] || {
  echo "refused: set PKV_RAW_SPARE_SERIAL to the serial of the spare drive; it must equal SERIAL" >&2; exit 1; }
echo "WARNING: this sweep overwrites the first $WIN_GIB GiB of $DEV. It saves them in $OUT first, and writes them back and verifies them at the end." >&2
mkdir -p "$OUT"; cd "$OUT" || exit 1
fail() { echo "FAIL $*" | tee -a status.txt; exit 1; }

sudo env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" python3 "$GUARD" "$SERIAL" > guard-before.json || fail guard
[ "$(readlink -f "$DEV")" = "$(python3 -c 'import json;print(json.load(open("guard-before.json"))["device"])')" ] || fail identity
NODE=$(basename "$(readlink -f "$DEV")")
{
  date -u +%FT%TZ; uname -r; fio --version
  for f in max_hw_sectors_kb max_sectors_kb max_segments logical_block_size physical_block_size write_cache nr_requests scheduler max_hw_dmabuf_sectors_kb; do
    echo "queue/$f=$(cat /sys/block/$NODE/queue/$f 2>&1)"
  done
  echo "link=$(cat /sys/block/$NODE/device/device/current_link_speed) x$(cat /sys/block/$NODE/device/device/current_link_width)"
  echo "window_gib=$WIN_GIB sizes=$SIZES depths=$DEPTHS patterns=$PATTERNS read_s=$READ_S write_cap=$WRITE_CAP"
} > meta.txt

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

stat_line() { cat /sys/block/$NODE/stat; }
for pat in $PATTERNS; do
  for bs in $SIZES; do
    for qd in $DEPTHS; do
      cell=$pat-$bs-qd$qd
      echo "cell $cell" >> status.txt
      lim=(--runtime=$READ_S --time_based)
      [ $pat != randread ] && lim=(--io_size=$WRITE_CAP --runtime=10)
      stat_line > $cell.stat0
      sudo fio --name=$cell --filename="/dev/$NODE" --direct=1 --ioengine=io_uring --rw=$pat \
        --rwmixread=50 --bs=$bs --blockalign=$bs --iodepth=$qd --size=${WIN_GIB}g \
        --refill_buffers --norandommap --randrepeat=0 "${lim[@]}" \
        --output-format=json > $cell.json 2> $cell.err || echo "cell $cell rc=$?" >> status.txt
      stat_line > $cell.stat1
      [ $pat != randread ] && sleep 4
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
sudo env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" python3 "$GUARD" "$SERIAL" > guard-after.json || echo "guard-after failed" >> status.txt
echo "done" >> status.txt
