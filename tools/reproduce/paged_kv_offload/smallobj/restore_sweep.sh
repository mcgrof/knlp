#!/bin/bash
# SPDX-License-Identifier: MIT
# Restore one conversation from a raw spare NVMe namespace straight into
# a pool of GPU pages, once per page layout, with no host memory tier.
# See restore_bench.c for what one cell does. The gpu kind needs the GPU.
#
# WARNING: this script overwrites the first WIN_GIB GiB of the drive.
# The window is saved first, filled with random data so that reads reach
# the flash, and restored and verified at the end, as in dmabuf_sweep.sh.
# The cells only read, unless RESTORE_DIR=write selects the store
# direction; then each cell writes the conversation inside the window.
#
# Usage: PKV_RAW_SPARE_SERIAL=SERIAL restore_sweep.sh SERIAL BY_ID OUTDIR
#   SERIAL  serial number of a spare drive that holds nothing of value
#   BY_ID   its /dev/disk/by-id path
#   OUTDIR  output directory, with WIN_GIB GiB free for the saved window
# Needs sudo, fio and the built restore_bench beside this script.
set -u
SERIAL=$1; DEV=$2; OUT=$3
H=$(cd "$(dirname "$0")" && pwd)
GUARD=${GUARD:-$H/raw_nvme_guard.py}
WIN_GIB=${WIN_GIB:-8}
# One conversation: 10,240 tokens at 147,456 bytes per token.
SEQ=${SEQ:-1509949440}
# Pool of GPU pages: twice the conversation, under the 4094 MiB
# registration limit of this kernel.
POOL=${POOL:-3019898880}
# Piece sizes: a 1-token page of one layer, a 16-token page of one
# layer, a 64-token page of one layer, and 64, 128 and 256-token units
# of all layers.
PIECES=${PIECES:-"4096 65536 262144 9437184 18874368 37748736"}
DEPTHS=${DEPTHS:-"1 4 16 64 256"}
KINDS=${KINDS:-"gpu host heap"}
PATTERNS=${PATTERNS:-"scattered adjacent"}
REPEATS=${REPEATS:-5}
# A second read stream beside the restore, to stand for a weight or
# expert-pool load on the same drive: BG_DEPTHS lists how many reads of
# BG_PIECE bytes it keeps in flight (0 = no second stream).
BG_DEPTHS=${BG_DEPTHS:-0}
BG_PIECE=${BG_PIECE:-37748736}
# CPU_LATENCIES lists bounds, in microseconds, on the exit latency of
# CPU idle states while a cell runs ("none" = no bound). With one read
# in flight a small read takes about as long as an idle exit, so this
# separates the CPU's power saving from the storage path.
CPU_LATENCIES=${CPU_LATENCIES:-none}
# NVME_TRACE=1 adds one more pass to each cell with the kernel's NVMe
# command tracepoint on, and keeps a count of the commands by their
# flags byte and length. flags=0x40 is the SGL form of the data
# pointer and flags=0x0 the PRP form; len is in blocks, less one.
NVME_TRACE=${NVME_TRACE:-0}
TRACEFS=/sys/kernel/tracing
# SUBMIT_DELAYS lists delays, in nanoseconds, that the tool spins
# before each submit (0 = none). With one read in flight this shifts
# when each command reaches the drive.
SUBMIT_DELAYS=${SUBMIT_DELAYS:-0}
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
  date -u +%FT%TZ; uname -r; sha256sum "$H/restore_bench" "$H/restore_bench.c"
  for f in max_hw_sectors_kb max_sectors_kb max_segments logical_block_size physical_block_size write_cache nr_requests scheduler max_hw_dmabuf_sectors_kb; do
    echo "queue/$f=$(cat /sys/block/$NODE/queue/$f 2>&1)"
  done
  echo "link=$(cat /sys/block/$NODE/device/device/current_link_speed) x$(cat /sys/block/$NODE/device/device/current_link_width)"
  echo "dir=${RESTORE_DIR:-read} window_gib=$WIN_GIB seq=$SEQ pool=$POOL pieces=$PIECES depths=$DEPTHS kinds=$KINDS patterns=$PATTERNS repeats=$REPEATS bg_depths=$BG_DEPTHS bg_piece=$BG_PIECE cpu_latencies=$CPU_LATENCIES submit_delays=$SUBMIT_DELAYS nvme_trace=$NVME_TRACE"
  echo "cpuidle governor=$(cat /sys/devices/system/cpu/cpuidle/current_governor 2>&1) driver=$(cat /sys/devices/system/cpu/cpuidle/current_driver 2>&1)"
  for s in /sys/devices/system/cpu/cpu0/cpuidle/state*; do
    echo "cpuidle $(basename "$s") name=$(cat "$s/name") exit_us=$(cat "$s/latency") residency_us=$(cat "$s/residency")"
  done
  echo "aspm policy=$(cat /sys/module/pcie_aspm/parameters/policy 2>&1)"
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

# Entries into each CPU idle state and time spent there, summed over
# all CPUs: one line per state.
idle_snap() {
  for s in /sys/devices/system/cpu/cpu0/cpuidle/state*; do
    n=$(basename "$s")
    echo "$n $(cat "$s/name") usage=$(cat /sys/devices/system/cpu/cpu*/cpuidle/$n/usage | awk '{t+=$1} END {print t}') time_us=$(cat /sys/devices/system/cpu/cpu*/cpuidle/$n/time | awk '{t+=$1} END {print t}')"
  done
}

WIN=$((WIN_GIB << 30))
for dly in $SUBMIT_DELAYS; do
for lat in $CPU_LATENCIES; do
for bgq in $BG_DEPTHS; do
for piece in $PIECES; do
  for qd in $DEPTHS; do
    # One read of 4 KiB at a time would take minutes; skip those cells.
    [ "$piece" = 4096 ] && [ "$qd" -lt 64 ] && continue
    for pat in $PATTERNS; do
      for kind in $KINDS; do
        cell=${RESTORE_DIR:-read}-$kind-$piece-qd$qd-$pat
        [ "$bgq" != 0 ] && cell=$cell-bg$bgq
        LATENV=
        [ "$lat" != none ] && { cell=$cell-lat$lat; LATENV="RESTORE_CPU_LATENCY_US=$lat"; }
        [ "$dly" != 0 ] && { cell=$cell-dly$dly; LATENV="$LATENV RESTORE_SUBMIT_DELAY_NS=$dly"; }
        idle_snap > $cell.idle0
        cat /sys/block/$NODE/stat > $cell.stat0
        # A kernel that releases dma-buf I/O contexts asynchronously can
        # still hold the device for some tens of milliseconds after the
        # previous cell; wait and retry an exclusive open that is refused.
        for try in 1 2 3 4 5; do
          sleep 0.3
          sudo -n env $LATENV PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" RESTORE_DIR=${RESTORE_DIR:-read} RESTORE_BG_QD=$bgq RESTORE_BG_PIECE=$BG_PIECE HIP_VISIBLE_DEVICES=0 HSA_ENABLE_IPC_MODE_LEGACY=0 prlimit --memlock=unlimited:unlimited -- \
            "$H/restore_bench" $kind $piece $qd $SEQ $POOL $pat $REPEATS $WIN "$DEV" "$SERIAL" \
            > $cell.out 2> $cell.err; rc=$?
          grep -q "errno=16" $cell.err 2>/dev/null || break
        done
        cat /sys/block/$NODE/stat > $cell.stat1
        idle_snap > $cell.idle1
        cat $cell.out >> cells.jsonl; rm -f $cell.out
        echo "cell $cell rc=$rc tries=$try" >> status.txt
        if [ "$NVME_TRACE" = 1 ]; then
          sleep 0.3
          sudo -n sh -c "echo > $TRACEFS/trace; echo 1 > $TRACEFS/events/nvme/nvme_setup_cmd/enable"
          sudo -n env PKV_RAW_SPARE_SERIAL="$PKV_RAW_SPARE_SERIAL" RESTORE_NO_VERIFY=1 RESTORE_DIR=${RESTORE_DIR:-read} HIP_VISIBLE_DEVICES=0 HSA_ENABLE_IPC_MODE_LEGACY=0 prlimit --memlock=unlimited:unlimited -- \
            "$H/restore_bench" $kind $piece $qd $SEQ $POOL $pat 1 $WIN "$DEV" "$SERIAL" > /dev/null 2> $cell.trace.err
          sudo -n sh -c "echo 0 > $TRACEFS/events/nvme/nvme_setup_cmd/enable"
          sudo -n grep "disk=$NODE" $TRACEFS/trace | grep nvme_cmd_read | head -n 4000 \
            | sed -E 's/.*(flags=0x[0-9a-f]+).*len=([0-9]+).*/\1 len=\2/' | sort | uniq -c > $cell.trace
          sudo -n sh -c "echo > $TRACEFS/trace"
          [ -s $cell.trace.err ] || rm -f $cell.trace.err
        fi
        [ -s $cell.err ] || rm -f $cell.err
        # Writes fill the drive's burst cache; give it time between cells.
        [ "${RESTORE_DIR:-read}" = write ] && sleep "${WRITE_PAUSE_S:-5}"
      done
    done
  done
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
