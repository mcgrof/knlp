#!/bin/bash
# SPDX-License-Identifier: MIT
# One method of the overlap experiment on one GPU: inference that meets
# fixed latency targets while KV is restored at a set rate.
#
# Usage: run_overlap.sh METHOD OUTDIR
# METHOD:
#   lmcache            vLLM 0.33.0 with the LMCache 0.5.8 multiprocess
#                      server, as built
#   sglang-kernel-lf   SGLang hierarchical cache, kernel backend,
#                      layer_first host layout
#   sglang-direct-lf   direct backend, layer_first host layout
#   sglang-kernel-pf   kernel backend, page_first host layout
#   sglang-direct-pfd  direct backend, page_first_direct host layout
#   side-NAME          a transport side load beside SGLang with no
#                      hierarchical cache; PKV_SIDE_LOAD_CMD names the
#                      command (see overlap_side_load_stub.py)
# Variables:
#   OVL_TIER=host|storage|gpu   restores come from host memory
#                      (default) or from files on the drive under
#                      test. gpu is a control with no restore: only 2
#                      conversations return (OVL_SESSIONS), so their KV
#                      stays on the GPU; it shows what the inference of
#                      the returning requests costs by itself
#   OVL_HOST_MODE=staging|cache   what host memory does in the storage
#                      tier. staging (default): each engine's
#                      buffer-only mode with 12 GiB, so host memory
#                      holds a restore only while it moves and every
#                      return reads the drive. cache: the engine's
#                      default host tier of PKV_HOST_GB; a tier smaller
#                      than the returning conversations refuses
#                      restores under load, and the engine computes
#                      those returns again
#   OVL_TRACED=1       record engine-side spans: the trace sink for
#                      LMCache and vLLM, the instrumentation patch for
#                      SGLang and vLLM, and a count of the driver's
#                      copy calls per process (needs bpftrace and sudo)
#   OVL_SERIALIZE=1    the serialized control: decode holds while a
#                      request waits for its KV (vLLM), or the prefill
#                      batch waits for the whole load (SGLang). It
#                      needs the instrumentation patch.
#   OVL_ENGINE_ARGS    more flags for the process of the inference
#                      engine: the SGLang server, or vLLM in front of
#                      the LMCache server. For example a prefill chunk
#                      size, "--chunked-prefill-size 2048" for SGLang
#                      or "--max-num-batched-tokens 4096" for vLLM.
#                      Every window record keeps them as a tag.
#   OVL_LOADS, OVL_LEVELS_DECODE, OVL_LEVELS_PREFILL, OVL_RATES,
#   OVL_IDLE, OVL_WINDOWS, OVL_WINDOW_S, OVL_SESSIONS, OVL_TTFT,
#   OVL_ITL, OVL_STOP_FILE   see overlap_workload.sh
# It needs the variables of run_engine.sh: PKV_ROOT, PKV_CLIENT_PY, the
# environment of the engine, and PKV_TRACER_DIR for the storage tier.
# The patches in patches/ are applied to copies of the engine's
# modules in OUTDIR; the installed environment is not changed. A patch
# is refused when the installed file is not the one it was made for.
set -u
METHOD=$1; OUT=$2
H=$(cd "$(dirname "$0")" && pwd)
TIER=${OVL_TIER:-host}
case $TIER in
  host|storage) ;;
  gpu) export OVL_SESSIONS=${OVL_SESSIONS:-2} ;;
  *) echo "unknown tier $TIER" >&2; exit 2 ;;
esac
# The control uses the configuration of the host tier.
IN_MEMORY=$([ "$TIER" = storage ] && echo 0 || echo 1)
HOST_MODE=cache
[ "$IN_MEMORY" = 0 ] && HOST_MODE=${OVL_HOST_MODE:-staging}
case $HOST_MODE in
  staging|cache) ;;
  *) echo "unknown host mode $HOST_MODE" >&2; exit 2 ;;
esac
TRACED=${OVL_TRACED:-0}
CONTROL=normal; [ "${OVL_SERIALIZE:-0}" = 1 ] && CONTROL=serialized
mkdir -p "$OUT"
export OVL_METHOD=$METHOD OVL_TIER=$TIER OVL_TRACED=$TRACED OVL_CONTROL=$CONTROL
export OVL_HOST_MODE=$HOST_MODE OVL_ENGINE_ARGS=${OVL_ENGINE_ARGS:-}
export PKV_WORKLOAD=$H/overlap_workload.sh
export PKV_HOST_GB=${PKV_HOST_GB:-$([ "$IN_MEMORY" = 1 ] && echo 32 || echo 12)}
export PKV_TRACERS=${PKV_TRACERS:-$([ "$IN_MEMORY" = 1 ] && echo none || echo device)}
PATCH=
case $METHOD in
  lmcache)
    ENV=${PKV_ENV_LMCACHE:?}; PATCH=vllm
    CONFIG=$([ "$IN_MEMORY" = 1 ] && echo lmcache-l1 || echo lmcache-fsdirect)
    if [ "$IN_MEMORY" = 0 ] && [ "$HOST_MODE" = staging ]; then
      # LMCache's documented buffer-only mode: no eviction, and store
      # and prefetch policies that keep no copy in the host tier.
      export PKV_LMCACHE_EVICTION=noop
      export PKV_LMCACHE_SERVER_EXTRA="--l2-store-policy skip_l1 --l2-prefetch-policy skip_l1"
    fi
    export PKV_FRONT_ARGS="--enable-prompt-tokens-details${OVL_ENGINE_ARGS:+ $OVL_ENGINE_ARGS}" ;;
  sglang-*|side-*)
    ENV=${PKV_ENV_SGLANG:?}; PATCH=sglang
    # The storage tier reads with O_DIRECT, so a return cannot come
    # from the page cache of an earlier read of the same files.
    CONFIG=$([ "$IN_MEMORY" = 1 ] && echo sglang-host || echo sglang-nixl64)
    PAGE=$([ "$IN_MEMORY" = 1 ] && echo "--page-size 64")
    [ "$IN_MEMORY" = 0 ] && [ "$HOST_MODE" = staging ] \
      && export PKV_SGLANG_EXTRA="--hicache-host-memory-mode buffer_only"
    case $METHOD in
      sglang-kernel-lf)  LAYOUT="layer_first kernel" ;;
      sglang-direct-lf)  LAYOUT="layer_first direct" ;;
      sglang-kernel-pf)  LAYOUT="page_first kernel" ;;
      sglang-direct-pfd) LAYOUT="page_first_direct direct" ;;
      side-*)
        CONFIG=sglang-none; LAYOUT=; PATCH=
        export OVL_SIDE_CMD=${PKV_SIDE_LOAD_CMD:?set PKV_SIDE_LOAD_CMD to the side load command} ;;
      *) echo "unknown method $METHOD" >&2; exit 2 ;;
    esac
    export PKV_SGLANG_ARGS="--enable-cache-report"
    [ -n "$LAYOUT" ] && PKV_SGLANG_ARGS+=" $PAGE --hicache-mem-layout ${LAYOUT% *} --hicache-io-backend ${LAYOUT#* }"
    [ -n "${OVL_ENGINE_ARGS:-}" ] && PKV_SGLANG_ARGS+=" $OVL_ENGINE_ARGS" ;;
  *) echo "unknown method $METHOD" >&2; exit 2 ;;
esac
SITE=$(ls -d "$ENV"/lib/python3*/site-packages | head -1)

# The instrumentation patch, on private copies of the modules.
if [ -n "$PATCH" ] && { [ "$TRACED" = 1 ] || [ "$CONTROL" = serialized ]; }; then
  python3 - "$H/patches/manifest.json" "$PATCH" "$SITE" "$OUT/overlay" <<'PYEOF' || exit 4
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
manifest, name, site, overlay = sys.argv[1:5]
entry = json.loads(Path(manifest).read_text())[name]
for rel, want in entry["files"].items():
    src = Path(site) / rel
    if hashlib.sha256(src.read_bytes()).hexdigest() != want["original_sha256"]:
        sys.exit(f"run_overlap.sh: {src} is not the file the patch was made for")
    dst = Path(overlay) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
patch = Path(manifest).parent / entry["patch"]
subprocess.run(["patch", "-p1", "-s", "-d", overlay, "-i", str(patch)], check=True)
for rel, want in entry["files"].items():
    if hashlib.sha256((Path(overlay) / rel).read_bytes()).hexdigest() != want["patched_sha256"]:
        sys.exit(f"run_overlap.sh: the patched copy of {rel} is not the expected one")
print("patch", entry["patch"], "applied to copies in", overlay)
PYEOF
  export PKV_OVERLAY_DIR=$OUT/overlay PKV_OVERLAY_LOG=$OUT/overlay.log
  export PYTHONPATH=$H/overlap_overlay${PYTHONPATH:+:$PYTHONPATH}
  [ "$TRACED" = 1 ] && export PKV_OVERLAP_SPANS=$OUT/spans.jsonl
  [ "$CONTROL" = serialized ] && export PKV_SERIALIZE_KV_LOAD=1
fi

SINK=; BPF=
if [ "$TRACED" = 1 ]; then
  if [ "$METHOD" = lmcache ]; then
    PORT_SINK=${OVL_SINK_PORT:-43917}
    "$ENV/bin/python" "$H/overlap_otlp_sink.py" --port "$PORT_SINK" --out "$OUT/otlp.jsonl" &
    SINK=$!
    export PKV_LMCACHE_SERVER_EXTRA="${PKV_LMCACHE_SERVER_EXTRA:-} --enable-tracing --otlp-endpoint http://127.0.0.1:$PORT_SINK"
    PKV_FRONT_ARGS+=" --otlp-traces-endpoint http://127.0.0.1:$PORT_SINK"
  fi
  # Which driver copy call ran: one batched call per layer, or one call
  # per page and layer. Counted per process for the whole run.
  LIBS=$(find "$SITE" -name 'libcudart.so*' -type f 2>/dev/null | head -4)
  if [ -n "$LIBS" ] && command -v bpftrace > /dev/null; then
    PROG=
    for lib in $LIBS; do
      PROG+="uprobe:$lib:cudaMemcpyBatchAsync { @batch[pid] = count(); } "
      PROG+="uprobe:$lib:cudaMemcpyAsync { @single[pid] = count(); } "
    done
    sudo -n bpftrace -e "$PROG" > "$OUT/cuda_copy_calls.txt" 2> "$OUT/cuda_copy_calls.err" &
    BPF=$!
    sleep 3
  fi
fi

/bin/bash "$H/run_engine.sh" "$CONFIG" "$OUT"
RC=$?
[ -n "$BPF" ] && { sudo -n pkill -INT -P "$BPF" 2>/dev/null; sudo -n kill -INT "$BPF" 2>/dev/null; wait "$BPF" 2>/dev/null; }
[ -n "$SINK" ] && { kill -TERM "$SINK" 2>/dev/null; wait "$SINK" 2>/dev/null; }
{
  echo "method=$METHOD tier=$TIER traced=$TRACED control=$CONTROL config=$CONFIG rc=$RC"
  echo "host_gb=$PKV_HOST_GB host_mode=$HOST_MODE tracers=$PKV_TRACERS"
  echo "LMCACHE_USE_UPSTREAM_MP=${LMCACHE_USE_UPSTREAM_MP:-unset}"
  echo "requested: ${LAYOUT:-none} ${PKV_SGLANG_ARGS:-} ${PKV_SGLANG_EXTRA:-} ${PKV_FRONT_ARGS:-}"
  echo "lmcache server: eviction=${PKV_LMCACHE_EVICTION:-LRU} ${PKV_LMCACHE_SERVER_EXTRA:-}"
  # What the engine says it resolved and loaded.
  grep -o "hicache_mem_layout='[a-z_]*'\|hicache_io_backend='[a-z_]*'\|hicache_storage_prefetch_policy='[a-z_]*'\|page_size=[0-9]*\|chunked_prefill_size=[0-9]*\|max_prefill_tokens=[0-9]*" "$OUT/server.log" 2>/dev/null | sort -u
  grep -m4 -i "LMCacheMPConnector\|lmcache_mp_connector\|Creating v1 connector" "$OUT/front.log" 2>/dev/null
  grep -m1 -o "max_num_batched_tokens[^,}]*" "$OUT/front.log" 2>/dev/null
  [ -f "$OUT/overlay.log" ] && sort -u -k2 "$OUT/overlay.log"
  sha256sum "$H"/patches/* "$H"/overlap_*.py "$H"/overlap_workload.sh
} > "$OUT/overlap-meta.txt" 2>&1
cat "$OUT/workload-status.txt" 2>/dev/null
cat "$OUT/overlap.txt" 2>/dev/null
exit $RC
