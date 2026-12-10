#!/bin/bash
# SPDX-License-Identifier: MIT
# The overlap workload against one running server. run_engine.sh starts
# this script through PKV_WORKLOAD; run_overlap.sh sets the variables.
# It fills the cache with returning conversations, then runs one window
# for each inference load, load level and offered restore rate, and
# writes the table of all windows.
#
# Usage: overlap_workload.sh OUTDIR   (not meant to be run by hand)
# Variables, with defaults:
#   OVL_METHOD, OVL_TIER (host), OVL_TRACED (0), OVL_CONTROL (normal),
#   OVL_HOST_MODE (cache)  names kept in every window record
#   OVL_ENGINE_ARGS     the engine flags that run_overlap.sh added, kept
#                       in every window record as the tag engine_args
#   OVL_LOADS           "decode prefill"
#   OVL_LEVELS_DECODE   "4 16 32"  streams that decode at the same time
#   OVL_LEVELS_PREFILL  "1 2 4"    new prompts each second
#   OVL_RATES           "0 1 2 4 8" useful KV to restore, GiB/s
#   OVL_IDLE            1: also one window per rate with no inference
#                       load, the idle copy calibration
#   OVL_WINDOWS (1), OVL_WINDOW_S (20), OVL_SESSIONS (16)
#   OVL_SIZE            large (default) or small: returning
#                       conversations of about 10,000 or about 2,000
#                       tokens. The default of OVL_SESSIONS is 80 for
#                       small ones, the same volume of KV as 16 large
#                       ones; fewer would stay on the GPU
#   OVL_LEAD_S          seconds of load before a window is measured (3)
#   OVL_TTFT (1.0), OVL_ITL (0.1)  the two targets, in seconds
#   OVL_SIDE_CMD        a transport side load: the restores of a window
#                       are moved by this command beside the engine,
#                       not by the engine (see overlap_side_load_stub.py
#                       for the variables it gets and the lines it writes)
#   OVL_STOP_FILE       when this file exists the script stops before
#                       the next window with exit status 75
#   OVL_TRACE_FLUSH_S   with OVL_TRACED=1, seconds to wait for the last
#                       batch of exported spans before the table (7)
#   OVL_PRIME           1 (default): before the first window with
#                       returns of each load, every conversation
#                       returns once with no inference load, in a
#                       window that is tagged prime and not measured.
#                       cell: the same before every cell with returns.
#                       New prompts of the prefill load go into the
#                       cache tier too, and at a high prompt rate they
#                       push the conversations out before the next
#                       cell starts
set -u
OUT=$1
H=$(cd "$(dirname "$0")" && pwd)
PY=${PKV_CLIENT_PY:?}
METHOD=${OVL_METHOD:-unknown}; TIER=${OVL_TIER:-host}
TRACED=${OVL_TRACED:-0}; CONTROL=${OVL_CONTROL:-normal}
ENGINE_TAG=()
[ -n "${OVL_ENGINE_ARGS:-}" ] && ENGINE_TAG=(--tag "engine_args=$OVL_ENGINE_ARGS")
LOADS=${OVL_LOADS:-"decode prefill"}
RATES=${OVL_RATES:-"0 1 2 4 8"}
WINDOWS=${OVL_WINDOWS:-1}; WINDOW_S=${OVL_WINDOW_S:-20}
SIZE=${OVL_SIZE:-large}
case $SIZE in
  large) SESSIONS=${OVL_SESSIONS:-16}; COUNT=(--large-sessions "$SESSIONS") ;;
  small) SESSIONS=${OVL_SESSIONS:-80}; COUNT=(--large-sessions 0 --small-sessions "$SESSIONS") ;;
  *) echo "unknown size $SIZE" >&2; exit 2 ;;
esac
TTFT=${OVL_TTFT:-1.0}; ITL=${OVL_ITL:-0.1}
LEAD=${OVL_LEAD_S:-3}
REQ=$OUT/requests.jsonl
client() {  # client LABEL [client options and workload]
  local label=$1; shift
  "$PY" "$H/overlap_client.py" --base "$PKV_BASE" --model "$PKV_MODEL_NAME" \
    --out "$REQ" --label "$label" "${COUNT[@]}" "$@"
}

# One sampler for the life of the server: engine counters at 10 Hz, GPU
# utilization, and CPU time of the engine's processes.
PIDS=(--pid "engine=$PKV_SERVER_PID")
[ -n "${PKV_FRONT_PID:-}" ] && PIDS+=(--pid "front=$PKV_FRONT_PID")
# The clients, the sampler and a side load are children of this script.
# With them as one named tree, the CPU time of the host that no tree
# explains belongs to processes outside the test.
PIDS+=(--pid "harness=$$")
URLS=()
for u in $PKV_METRICS_URLS; do URLS+=(--url "$u"); done
"$PY" "$H/overlap_sample.py" --out "$OUT/samples.jsonl" --hz 10 "${URLS[@]}" "${PIDS[@]}" &
SAMPLER=$!
finish() {
  kill -TERM "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null
  # The engines export their spans in batches, 5 s apart by default.
  # Wait for the last batch, or the last returns have no span.
  [ "$TRACED" = 1 ] && sleep "${OVL_TRACE_FLUSH_S:-7}"
  "$PY" "$H/overlap_tab.py" "$REQ" --samples "$OUT/samples.jsonl" \
    --spans "$OUT/spans.jsonl" --otlp "$OUT/otlp.jsonl" --side-dir "$OUT" \
    --json "$OUT/overlap.json" > "$OUT/overlap.txt" 2>&1
  echo "table rc=$?" >> "$OUT/workload-status.txt"
}

client fill fill || { echo "fill failed" >> "$OUT/workload-status.txt"; finish; exit 3; }
# Tokens of one returning conversation, from the server's own count.
RT=$("$PY" - "$REQ" <<'PYEOF'
import json, statistics, sys
t = [r["prompt_tokens"] for r in map(json.loads, open(sys.argv[1]))
     if r.get("kind") == "fill" and r.get("prompt_tokens")]
print(int(statistics.median(t)) if t else 0)
PYEOF
)
echo "restore_tokens=$RT" >> "$OUT/workload-status.txt"
[ "$RT" -gt 0 ] || { echo "no prompt token count" >> "$OUT/workload-status.txt"; finish; exit 3; }
if [ "${PKV_DRAIN:-0}" = 1 ]; then
  python3 "$H/drain_cache.py" "$PKV_CACHE_DIR" > "$OUT/drain.txt" 2>&1
  sleep 5
fi
MAXDEC=0
for l in ${OVL_LEVELS_DECODE:-4 16 32}; do [ "$l" -gt "$MAXDEC" ] && MAXDEC=$l; done
case " $LOADS " in *" decode "*)
  client warm --level "$MAXDEC" --bg-tokens $((16000 / MAXDEC > 1024 ? 1024 : 16000 / MAXDEC)) warm ;;
esac

NEXT=0   # place in the round of returning conversations
RC=0

# Windows without returns fill the host tier with the KV of the
# background streams, and that can push the conversations out. Their
# first measured returns would then be computed again in part. So every
# conversation returns once before the first measured returns of a load.
prime() {  # prime LOAD [CELL]
  local secs label=$METHOD-$TIER-$1${2:+-$2}-prime rate=2
  secs=$("$PY" -c "import math; print(max(4, math.ceil($SESSIONS * $RT * 147456 / 2**30 / $rate) + 1))")
  client "$label" --load decode --level 0 --bg-tokens 1024 run \
    --restore-gib-s "$rate" --restore-tokens "$RT" --first-index "$NEXT" \
    --size "$SIZE" --window "$secs" --lead-in 1 --window-index 0 \
    --ttft-target "$TTFT" --itl-target "$ITL" \
    --tag "method=$METHOD" --tag "tier=$TIER" --tag "offered=$rate" \
    --tag "traced=$TRACED" --tag "control=$CONTROL" --tag "prime=1" \
    --tag "sessions=$SESSIONS" --tag "host_mode=${OVL_HOST_MODE:-cache}" --tag "size=$SIZE" \
    ${ENGINE_TAG[@]+"${ENGINE_TAG[@]}"} >> "$OUT/client.log" 2>&1 \
    || echo "prime window $label rc=$?" >> "$OUT/workload-status.txt"
  NEXT=$("$PY" -c "import math; print($NEXT + math.ceil($secs * $rate * 2**30 / ($RT * 147456)))")
  sleep 2
}
PRIMED=
# Every measured window gets its own number for its new prompts. Without
# it the windows share their prompts, and an engine with a cache tier
# serves the prompts of an earlier window from that tier.
EPOCH=0
for load in $LOADS; do
  levels=${OVL_LEVELS_DECODE:-4 16 32}
  [ "$load" = prefill ] && levels=${OVL_LEVELS_PREFILL:-1 2 4}
  first_load=${LOADS%% *}
  for rate in $RATES; do
    if [ "$rate" != 0 ] && [ "$PRIMED" != "$load" ] && [ -z "${OVL_SIDE_CMD:-}" ] \
      && [ "${OVL_PRIME:-1}" = 1 ]; then
      prime "$load"
      PRIMED=$load
    fi
    cells=$levels
    # The idle copy calibration: restores with no inference load.
    [ "${OVL_IDLE:-1}" = 1 ] && [ "$load" = "$first_load" ] && [ "$rate" != 0 ] && cells="0 $levels"
    for level in $cells; do
      if [ "$rate" != 0 ] && [ -z "${OVL_SIDE_CMD:-}" ] && [ "${OVL_PRIME:-1}" = cell ]; then
        prime "$load" "l$level-r$rate"
      fi
      for w in $(seq 0 $((WINDOWS - 1))); do
        if [ -n "${OVL_STOP_FILE:-}" ] && [ -e "$OVL_STOP_FILE" ]; then
          echo "stopped before $load level $level rate $rate" >> "$OUT/workload-status.txt"
          finish; exit 75
        fi
        label="$METHOD-$TIER-$load-l$level-r$rate-w$w"
        [ "$TRACED" = 1 ] && label="$label-traced"
        [ "$CONTROL" = normal ] || label="$label-$CONTROL"
        EPOCH=$((EPOCH + 1))
        bgt=1024
        [ "$load" = decode ] && [ "$level" != 0 ] && [ $((16000 / level)) -lt 1024 ] && bgt=$((16000 / level))
        engine_rate=$rate
        SIDE=
        if [ -n "${OVL_SIDE_CMD:-}" ]; then
          engine_rate=0
          if [ "$rate" != 0 ]; then
            SIDE_RATE_GIB_S=$rate SIDE_DURATION_S=$((LEAD + WINDOW_S + 1)) \
              SIDE_RESTORE_BYTES=$((RT * 147456)) SIDE_DEADLINE_S=$TTFT \
              SIDE_OUT="$OUT/side-$label.jsonl" SIDE_SEED=$w \
              bash -c "$OVL_SIDE_CMD" >> "$OUT/side.log" 2>&1 &
            SIDE=$!
          fi
        fi
        client "$label" --load "$load" --level "$level" --bg-tokens "$bgt" run \
          --restore-gib-s "$engine_rate" --restore-tokens "$RT" --first-index "$NEXT" \
          --size "$SIZE" --window "$WINDOW_S" --lead-in "$LEAD" --window-index "$w" \
          --prompt-epoch "$EPOCH" \
          --ttft-target "$TTFT" --itl-target "$ITL" \
          --tag "method=$METHOD" --tag "tier=$TIER" --tag "offered=$rate" \
          --tag "traced=$TRACED" --tag "control=$CONTROL" \
          --tag "sessions=$SESSIONS" --tag "host_mode=${OVL_HOST_MODE:-cache}" --tag "size=$SIZE" \
          ${ENGINE_TAG[@]+"${ENGINE_TAG[@]}"} >> "$OUT/client.log" 2>&1
        r=$?
        if [ -n "$SIDE" ]; then
          wait "$SIDE"; s=$?
          [ $s = 0 ] || { echo "side load rc=$s in $label" >> "$OUT/workload-status.txt"; RC=1; }
        fi
        [ $r = 0 ] || { echo "window $label rc=$r" >> "$OUT/workload-status.txt"; RC=1; }
        # The next window goes on in the round where this one ended.
        NEXT=$("$PY" -c "import math,sys; print($NEXT + math.ceil($WINDOW_S * $engine_rate * 2**30 / ($RT * 147456)))")
        sleep 2
      done
    done
  done
done
finish
echo "windows done rc=$RC" >> "$OUT/workload-status.txt"
exit $RC
