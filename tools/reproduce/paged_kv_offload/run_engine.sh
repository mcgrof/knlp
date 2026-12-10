#!/bin/bash
# SPDX-License-Identifier: MIT
# One engine configuration on one GPU. Starts the tracers, serves
# Qwen3-4B with the configuration's cache settings, runs the session
# client in two passes, stops everything and keeps the logs.
#
# Usage: run_engine.sh CONFIG OUTDIR
# CONFIG:
#   max-null       MAX, no connector (recompute reference)
#   max-buffered   MAX rust_tiered, buffered disk tier (its default)
#   max-direct     MAX rust_tiered, direct I/O disk tier
#   maxmain-null, maxmain-buffered, maxmain-direct   the same on a nightly build of main
#   vllm-none      vLLM, no offload
#   vllm-cpu       vLLM OffloadingConnector, host tier only
#   vllm-fs        vLLM OffloadingConnector, host tier plus filesystem tier
#   lmcache-fs     vLLM 0.33.0 with the LMCache 0.5.8 multiprocess server, fs adapter (buffered, its default)
#   lmcache-fsdirect  same with use_odirect
#   lmcache-l1     same server with no second tier
#   sglang-none    SGLang, no hierarchical cache
#   sglang-host    SGLang HiCache, host tier only
#   sglang-file    SGLang HiCache, file storage backend, default page size
#   sglang-file64  same with --page-size 64
#   sglang-nixl64  SGLang HiCache, NIXL storage backend with its POSIX
#                  plugin and io_uring, --page-size 64
#   sglang-nixl    same backend with SGLang's default page size
#   lmcache-fsnative  LMCache server with its native file adapter, direct I/O
#   sglangmain-fastfile, sglangmain-fastfile64  a build of SGLang main with
#                  its fast_file backend, 8 read workers, default or
#                  64-token pages; sglangmain-file64 is the same build
#                  with the reference file backend
#
# Pass 0 fills the tiers. Pass 1 resumes every session. For a
# configuration with a buffered disk tier the harness writes back and
# drops the page cache of the cache directory between the passes, in
# its own recorded phase, so that a resume must read the drive.
#
# Optional controls, all off by default:
#   PKV_LOGPROBS=1    ask for token log-probabilities, to compare a
#                     restored answer with the cold answer
#   PKV_DIGEST=1      SHA-256 of every cache file after the fill and
#                     at the end, to show the stored bytes are stable
#   PKV_TAMPER=1      overwrite part of every cache file with random
#                     bytes before the resume, to learn if the engine
#                     detects damage or serves it
#   PKV_RESUME_RATE=R send the resume pass open-loop at R requests/s
#   PKV_RESUME_ORDER="0,3,1,3,..."  sessions of the resume pass in the
#                     order they return; a session may return more
#                     than once (default: each session once)
#   PKV_MAX_CONN_EXTRA, PKV_VLLM_FS_EXTRA, PKV_VLLM_CFG_EXTRA,
#   PKV_LMCACHE_L2_EXTRA  JSON fragments added to the engine's
#                     connector, file tier or adapter settings, for
#                     example '"n_read_threads":32'
#   PKV_LMCACHE_SERVER_EXTRA  extra flags for the LMCache server
#   PKV_LMCACHE_EVICTION  LMCache host tier eviction policy, default
#                     LRU; its documentation pairs noop with the
#                     buffer-only store and prefetch policies
#   PKV_SHARED_WORDS=N  begin every session with one system prompt of
#                     N words that all sessions share; PKV_FILLER_WORDS
#                     is the part that differs
#   PKV_SHARED_GROUPS=G  with PKV_SHARED_WORDS: G system prompts in
#                     place of one; session s uses prompt s modulo G
#   PKV_GROW_TURNS=N  replace the two passes with N-turn sessions that
#                     grow each turn and are visited round-robin
#   PKV_EXTRA="tail half"  more passes after the resume: a different
#                     closing question, and a prompt that shares only
#                     the first half of the stored prefix
#   PKV_WORKLOAD=SCRIPT  run SCRIPT OUTDIR in place of the two passes,
#                     against the running server. The script finds the
#                     server in PKV_BASE, the model in PKV_MODEL_NAME,
#                     the cache directory in PKV_CACHE_DIR, whether a
#                     drain of the page cache is due in PKV_DRAIN, the
#                     process IDs in PKV_SERVER_PID and PKV_FRONT_PID
#                     and the metrics pages in PKV_METRICS_URLS.
#                     run_overlap.sh uses this.
#   PKV_TRACERS=all|device|none  the tracers that run (default all)
#   PKV_FRONT_ARGS, PKV_SGLANG_ARGS  extra flags for the vLLM process
#                     of an lmcache-* configuration, and for any
#                     sglang-* configuration
# Needs passwordless sudo for the two tracers only.
#
# Required environment:
#   PKV_ROOT        work directory on the drive under test. The
#                   configuration keeps its cache in
#                   PKV_ROOT/cache-CONFIG, which this script removes
#                   before and after the run.
#   PKV_TRACER_DIR  built checkout of
#                   https://github.com/SamsungDS/ebpf-syscall, main at
#                   commit ef6f169 or later: it holds nvme_tp_monitor
#                   and syscall_monitor
#   PKV_CLIENT_PY   a Python that has the requests package
#   PKV_ENV_MAX, PKV_ENV_MAX_MAIN, PKV_ENV_VLLM, PKV_ENV_LMCACHE,
#   PKV_ENV_SGLANG, PKV_ENV_SGLANG_MAIN
#                   prefix of the Python environment that holds the
#                   engine. Only the one that CONFIG uses is needed:
#                   max-*, maxmain-*, vllm-*, lmcache-*, sglang-* and
#                   sglangmain-* in that order.
# Optional: PKV_DISK, the NVMe namespace the device tracer watches
# (default nvme0n1; it must be the one that holds PKV_ROOT), and
# PKV_MODEL, PKV_PORT, PKV_SESSIONS, PKV_FILLER_WORDS, PKV_HOST_GB,
# PKV_DISK_GB, PKV_GPU_KV_GIB, PKV_GPU_KV_TOKENS and PKV_MAXLEN.
set -u
CONFIG=$1; OUT=$2
H=$(cd "$(dirname "$0")" && pwd)
need() {  # need VAR WHAT: stop when a required variable is not set
  [ -n "${!1:-}" ] || { echo "$(basename "$0"): set $1 ($2)" >&2; exit 2; }
}
need PKV_ROOT "the work directory on the drive under test"
TRACERS=${PKV_TRACERS:-all}
[ "$TRACERS" = none ] || need PKV_TRACER_DIR "a built checkout of the ebpf-syscall tracers"
need PKV_CLIENT_PY "a Python that has the requests package"
case $CONFIG in
  max-*)        need PKV_ENV_MAX "the Python environment of Modular MAX" ;;
  maxmain-*)    need PKV_ENV_MAX_MAIN "the Python environment of a MAX nightly build" ;;
  vllm-*)       need PKV_ENV_VLLM "the Python environment of vLLM" ;;
  lmcache-*)    need PKV_ENV_LMCACHE "the Python environment of LMCache and its vLLM" ;;
  sglang-*)     need PKV_ENV_SGLANG "the Python environment of SGLang" ;;
  sglangmain-*) need PKV_ENV_SGLANG_MAIN "the Python environment of a build of SGLang main" ;;
  *) echo "unknown configuration $CONFIG" >&2; exit 2 ;;
esac
ROOT=$PKV_ROOT
TR=${PKV_TRACER_DIR:-}
CLIENT_PY=$PKV_CLIENT_PY
[ -d "$ROOT" ] || { echo "$(basename "$0"): PKV_ROOT is not a directory" >&2; exit 2; }
[ "$TRACERS" = none ] || { [ -x "$TR/nvme_tp_monitor" ] && [ -x "$TR/syscall_monitor" ]; } || {
  echo "$(basename "$0"): PKV_TRACER_DIR has no built nvme_tp_monitor and syscall_monitor" >&2; exit 2; }
"$CLIENT_PY" -c 'import requests' 2> /dev/null || {
  echo "$(basename "$0"): PKV_CLIENT_PY cannot import requests" >&2; exit 2; }
DISK=${PKV_DISK:-nvme0n1}
MODEL=${PKV_MODEL:-Qwen/Qwen3-4B}
PORT=${PKV_PORT:-8017}
SESSIONS=${PKV_SESSIONS:-12}
FILLER=${PKV_FILLER_WORDS:-9000}
SHARED=${PKV_SHARED_WORDS:-0}
SGROUPS=${PKV_SHARED_GROUPS:-1}
HOST_GB=${PKV_HOST_GB:-2}
DISK_GB=${PKV_DISK_GB:-40}
GPU_KV_GIB=${PKV_GPU_KV_GIB:-6}
GPU_KV_TOKENS=${PKV_GPU_KV_TOKENS:-40000}
MAXLEN=${PKV_MAXLEN:-16384}
CACHE=$ROOT/cache-$CONFIG
mkdir -p "$OUT"; rm -rf "$CACHE"; mkdir -p "$CACHE"
DRAIN=0
FRONT=()

mono_ns() { python3 -c 'import time;print(time.monotonic_ns())'; }
phase() { echo "{\"phase\":\"$1\",\"mono_ns\":$(mono_ns)}" >> "$OUT/phases.jsonl"; }

case $CONFIG in
  max-*|maxmain-*)
    # max-*: the 26.7.0 release, whose disk tier keeps one file per
    # block. maxmain-*: a nightly build of main, whose disk tier keeps
    # one slot file per leaf. The tier connector is built from the
    # matching open source in each case.
    VENV=${PKV_ENV_MAX:-}
    [ "${CONFIG%%-*}" = maxmain ] && VENV=$PKV_ENV_MAX_MAIN
    MAXX=${PKV_MAX_CONN_EXTRA:+,$PKV_MAX_CONN_EXTRA}
    case max-${CONFIG#*-} in
      max-null)     CONN='{"type":"null"}' ;;
      max-buffered) DRAIN=1; CONN="{\"type\":\"rust_tiered\",\"host_offload_max_gb\":$HOST_GB,\"disk_offload_max_gb\":$DISK_GB,\"disk_offload_dir\":\"$CACHE\"$MAXX}" ;;
      max-direct)   CONN="{\"type\":\"rust_tiered\",\"host_offload_max_gb\":$HOST_GB,\"disk_offload_max_gb\":$DISK_GB,\"disk_offload_dir\":\"$CACHE\",\"use_disk_direct_io\":true$MAXX}" ;;
      *) echo "unknown configuration $CONFIG"; exit 2 ;;
    esac
    CMD=("$VENV/bin/max" serve --model "$MODEL" --devices gpu:0 --port "$PORT"
         --max-length $MAXLEN --device-memory-utilization "${PKV_MAX_UTIL:-0.6}"
         --kv-connector-config "$CONN")
    VERSION="$("$VENV/bin/max" --version 2>&1 | tail -1) connector_sha256=$(sha256sum "$VENV"/lib/python3*/site-packages/kv_tier_connector/*.so | cut -c1-64)"
    ;;
  vllm-*)
    VENV=$PKV_ENV_VLLM
    CPU_BYTES=$((HOST_GB * 1024 * 1024 * 1024))
    CMD=("$VENV/bin/vllm" serve "$MODEL" --port "$PORT" --max-model-len $MAXLEN
         --kv-cache-memory-bytes $((GPU_KV_GIB * 1024 * 1024 * 1024)))
    case $CONFIG in
      vllm-none) ;;
      vllm-cpu) CMD+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$CPU_BYTES}}") ;;
      vllm-fs)  CMD+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":$CPU_BYTES${PKV_VLLM_CFG_EXTRA:+,$PKV_VLLM_CFG_EXTRA},\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"$CACHE\"${PKV_VLLM_FS_EXTRA:+,$PKV_VLLM_FS_EXTRA}}]}}") ;;
      *) echo "unknown configuration $CONFIG"; exit 2 ;;
    esac
    # PKV_VLLM_ARGS: extra server flags, for example --block-size 16.
    [ -n "${PKV_VLLM_ARGS:-}" ] && CMD+=($PKV_VLLM_ARGS)
    VERSION=$("$VENV/bin/python" -c 'import vllm;print("vllm",vllm.__version__)' 2>&1 | tail -1)
    ;;
  lmcache-*)
    # The LMCache server does the storage I/O, so it is the traced
    # process. vLLM starts after it and is not traced at the syscall
    # level.
    VENV=$PKV_ENV_LMCACHE
    LPORT=${PKV_LMCACHE_PORT:-6555}
    # The LMCache server serves its own metrics on its HTTP port.
    LHTTP=${PKV_LMCACHE_HTTP_PORT:-8080}
    CMD=("$VENV/bin/lmcache" server --l1-size-gb "$HOST_GB"
         --eviction-policy "${PKV_LMCACHE_EVICTION:-LRU}"
         --max-workers 4 --port "$LPORT" --http-port "$LHTTP")
    [ -n "${PKV_LMCACHE_SERVER_EXTRA:-}" ] && CMD+=($PKV_LMCACHE_SERVER_EXTRA)
    L2X=${PKV_LMCACHE_L2_EXTRA:+,$PKV_LMCACHE_L2_EXTRA}
    case $CONFIG in
      lmcache-l1) ;;
      lmcache-fs) DRAIN=1; CMD+=(--l2-adapter "{\"type\":\"fs\",\"base_path\":\"$CACHE\"}") ;;
      lmcache-fsdirect) CMD+=(--l2-adapter "{\"type\":\"fs\",\"base_path\":\"$CACHE\",\"use_odirect\":true$L2X}") ;;
      lmcache-fsnative) CMD+=(--l2-adapter "{\"type\":\"fs_native\",\"base_path\":\"$CACHE\",\"use_odirect\":true$L2X}") ;;
      *) echo "unknown configuration $CONFIG"; exit 2 ;;
    esac
    FRONT=("$VENV/bin/vllm" serve "$MODEL" --port "$PORT" --max-model-len $MAXLEN
           --kv-cache-memory-bytes $((GPU_KV_GIB * 1024 * 1024 * 1024))
           --kv-transfer-config "{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.port\":$LPORT}}")
    [ -n "${PKV_FRONT_ARGS:-}" ] && FRONT+=($PKV_FRONT_ARGS)
    VERSION=$("$VENV/bin/python" -c 'import vllm,importlib.metadata as m;print("vllm",vllm.__version__,"lmcache",m.version("lmcache"))' 2>&1 | tail -1)
    ;;
  sglang-*|sglangmain-*)
    VENV=${PKV_ENV_SGLANG:-}
    [ "${CONFIG%%-*}" = sglangmain ] && VENV=$PKV_ENV_SGLANG_MAIN
    unset SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR
    CMD=("$VENV/bin/python" -m sglang.launch_server --model-path "$MODEL" --port "$PORT"
         --context-length $MAXLEN --max-total-tokens "$GPU_KV_TOKENS" --enable-metrics)
    case sglang-${CONFIG#*-} in
      sglang-none) ;;
      sglang-host) CMD+=(--enable-hierarchical-cache --hicache-size "$HOST_GB") ;;
      sglang-file|sglang-file64)
        DRAIN=1
        CMD+=(--enable-hierarchical-cache --hicache-size "$HOST_GB"
              --hicache-storage-backend file --file-storage-path "$CACHE"
              --hicache-storage-prefetch-policy wait_complete)
        [ "${CONFIG#*-}" = file64 ] && CMD+=(--page-size 64)
        # PKV_SGLANG_EXTRA: extra HiCache flags, for example the host
        # layout and the GPU-to-host transfer backend.
        [ -n "${PKV_SGLANG_EXTRA:-}" ] && CMD+=($PKV_SGLANG_EXTRA)
        ;;
      sglang-fastfile|sglang-fastfile64)
        # Buffered I/O, so the page cache is dropped before the resume.
        DRAIN=1
        CMD+=(--enable-hierarchical-cache --hicache-size "$HOST_GB"
              --hicache-mem-layout page_first --hicache-io-backend kernel
              --hicache-write-policy write_through
              --hicache-storage-backend fast_file
              --hicache-storage-backend-extra-config "{\"file_storage_path\":\"$CACHE\",\"read_workers\":${PKV_SGLANG_READ_WORKERS:-8}}"
              --hicache-storage-prefetch-policy wait_complete)
        [ "${CONFIG#*-}" = fastfile64 ] && CMD+=(--page-size 64)
        [ -n "${PKV_SGLANG_EXTRA:-}" ] && CMD+=($PKV_SGLANG_EXTRA)
        ;;
      sglang-nixl|sglang-nixl64)
        # NIXL with its POSIX plugin opens the files with O_DIRECT by
        # default. The drain step still waits for the queued writes.
        DRAIN=1
        export SGLANG_HICACHE_NIXL_BACKEND_PLUGIN=POSIX
        export SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR="$CACHE"
        CMD+=(--enable-hierarchical-cache --hicache-size "$HOST_GB"
              --hicache-storage-backend nixl
              --hicache-storage-backend-extra-config "${PKV_SGLANG_NIXL_CFG:-{\"use_uring\": \"true\"\}}"
              --hicache-storage-prefetch-policy wait_complete)
        # sglang-nixl keeps SGLang's default page size; PKV_SGLANG_EXTRA
        # can set another one.
        [ "${CONFIG#*-}" = nixl64 ] && CMD+=(--page-size 64)
        [ -n "${PKV_SGLANG_EXTRA:-}" ] && CMD+=($PKV_SGLANG_EXTRA)
        ;;
      *) echo "unknown configuration $CONFIG"; exit 2 ;;
    esac
    [ -n "${PKV_SGLANG_ARGS:-}" ] && CMD+=($PKV_SGLANG_ARGS)
    VERSION=$("$VENV/bin/python" -c 'import sglang;print("sglang",sglang.__version__)' 2>&1 | tail -1)
    ;;
  *) echo "unknown configuration $CONFIG"; exit 2 ;;
esac

{
  echo "config=$CONFIG model=$MODEL sessions=$SESSIONS filler_words=$FILLER shared_words=$SHARED shared_groups=$SGROUPS host_gb=$HOST_GB disk_gb=$DISK_GB drain=$DRAIN logprobs=${PKV_LOGPROBS:-0} digest=${PKV_DIGEST:-0} tamper=${PKV_TAMPER:-0} extra=${PKV_EXTRA:-} grow_turns=${PKV_GROW_TURNS:-} resume_rate=${PKV_RESUME_RATE:-} resume_order=${PKV_RESUME_ORDER:-}"
  echo "version=$VERSION"
  printf 'command='; printf '%q ' "${CMD[@]}"; echo
  [ ${#FRONT[@]} -gt 0 ] && { printf 'front_command='; printf '%q ' "${FRONT[@]}"; echo; }
  date -u +%FT%TZ; uname -r
  echo "tracers=$TRACERS tracer_commit=$(git -C "$TR" rev-parse HEAD 2>/dev/null || echo "not a git checkout")"
  findmnt -no SOURCE,FSTYPE,OPTIONS -T "$ROOT"
  for f in max_hw_sectors_kb max_sectors_kb max_segments logical_block_size physical_block_size write_cache nr_requests scheduler; do
    echo "queue/$f=$(cat /sys/block/$DISK/queue/$f)"
  done
  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
  free -g | sed -n 2p
  # What the host does before the engine starts: CPU cores that are busy
  # over one second, and the load average. A workload that is not part
  # of the test shows here.
  python3 -c 'import os, time
def busy():
    f = [int(x) for x in open("/proc/stat").readline().split()[1:]] + [0] * 8
    return (f[0] + f[1] + f[2] + f[5] + f[6] + f[7]) / os.sysconf("SC_CLK_TCK")
a = busy(); time.sleep(1); b = busy()
print("host_before_start: busy_cores=%.2f load1=%s" % (b - a, open("/proc/loadavg").read().split()[0]))'
} > "$OUT/meta.txt" 2>&1

NV=; SC=
if [ "$TRACERS" != none ]; then
  sudo -n "$TR/nvme_tp_monitor" --disk "$DISK" --jsonl "$OUT/nvme.jsonl" 2> "$OUT/nvme_tp.err" &
  NV=$!
fi
# The server starts stopped, the syscall tracer attaches to its process
# ID, and only then does the server run. A tracer attached later would
# miss worker processes the server had already forked.
# vLLM leaves its host-tier region in /dev/shm when it is stopped.
# Note what is there now, so only this configuration's files are
# removed later.
SHM_BEFORE=$(ls /dev/shm/vllm_offload_*.mmap 2>/dev/null | sort)
bash -c 'kill -STOP $$; exec "$@"' _ "${CMD[@]}" > "$OUT/server.log" 2>&1 &
SRV=$!
sleep 1
if [ "$TRACERS" = all ]; then
  sudo -n "$TR/syscall_monitor" --pid "$SRV" --jsonl-out "$OUT/syscalls.jsonl" --quiet 2> "$OUT/syscall.err" &
  SC=$!
fi
sleep 4
kill -CONT "$SRV"
FR=
if [ ${#FRONT[@]} -gt 0 ]; then
  sleep 20
  "${FRONT[@]}" > "$OUT/front.log" 2>&1 &
  FR=$!
fi

ok=0
for i in $(seq 1 360); do
  if ! kill -0 "$SRV" 2>/dev/null; then echo "server exited early" >> "$OUT/meta.txt"; break; fi
  if curl -sf "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json" 2>/dev/null; then ok=1; break; fi
  sleep 5
done
echo "server_ready=$ok after ${i}x5s" >> "$OUT/meta.txt"

LP=(); [ "${PKV_LOGPROBS:-0}" = 1 ] && LP=(--logprobs)
client() {
  local ORD=()
  [ "$1" = 1 ] && [ -n "${PKV_RESUME_ORDER:-}" ] && ORD=(--order "$PKV_RESUME_ORDER")
  "$CLIENT_PY" "$H/session_client.py" \
    --base "http://127.0.0.1:$PORT" --model "$MODEL" --sessions "$SESSIONS" \
    --filler-words "$FILLER" --shared-words "$SHARED" --shared-groups "$SGROUPS" --passes 1 --first-pass "$1" --variant "${2:-same}" \
    "${LP[@]}" "${ORD[@]}" ${3:+--arrival-rate $3} --out "$OUT/requests.jsonl" >> "$OUT/client.log" 2>&1
}

RC=1
if [ $ok = 1 ] && [ -n "${PKV_WORKLOAD:-}" ]; then
  # Another workload against this server, in place of the two passes.
  export PKV_BASE="http://127.0.0.1:$PORT" PKV_MODEL_NAME="$MODEL" PKV_CACHE_DIR="$CACHE"
  export PKV_DRAIN=$DRAIN PKV_SERVER_PID=$SRV PKV_FRONT_PID=$FR
  export PKV_METRICS_URLS="engine=http://127.0.0.1:$PORT/metrics${LHTTP:+ lmcache=http://127.0.0.1:$LHTTP/metrics}"
  phase workload_start
  "$PKV_WORKLOAD" "$OUT" >> "$OUT/workload.log" 2>&1; RC=$?
  phase workload_end
  curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics.txt" 2>/dev/null
  [ -n "${LHTTP:-}" ] && curl -s "http://127.0.0.1:$LHTTP/metrics" > "$OUT/lmcache_metrics.txt" 2>/dev/null
  ok=0
fi
if [ $ok = 1 ] && [ -n "${PKV_GROW_TURNS:-}" ]; then
  # Growing multi-turn sessions; the client marks one phase per turn.
  "$CLIENT_PY" "$H/session_client.py" \
    --base "http://127.0.0.1:$PORT" --model "$MODEL" --sessions "$SESSIONS" \
    --filler-words "$FILLER" --grow-turns "$PKV_GROW_TURNS" --phase-file "$OUT/phases.jsonl" \
    --out "$OUT/requests.jsonl" >> "$OUT/client.log" 2>&1
  RC=$?
  sleep 10
  find "$CACHE" -type f | wc -l > "$OUT/cache_dir_after_fill.txt"
  du -sb "$CACHE" >> "$OUT/cache_dir_after_fill.txt" 2>&1
  ok=0
fi
if [ $ok = 1 ]; then
  phase fill_start; client 0; RC=$?; phase fill_end
  sleep 10
  ls -laR "$CACHE" 2>/dev/null | head -60 > "$OUT/cache_dir_after_fill.txt"
  find "$CACHE" -type f | wc -l >> "$OUT/cache_dir_after_fill.txt"
  du -sb "$CACHE" >> "$OUT/cache_dir_after_fill.txt" 2>&1
  if [ "${PKV_DIGEST:-0}" = 1 ]; then
    phase digest_start; python3 "$H/cache_files.py" digest "$CACHE" > "$OUT/cache_digest_fill.txt" 2>&1; phase digest_end
  fi
  if [ "${PKV_TAMPER:-0}" = 1 ]; then
    phase tamper_start; python3 "$H/cache_files.py" tamper "$CACHE" > "$OUT/tamper.txt" 2>&1; phase tamper_end
  fi
  if [ $DRAIN = 1 ]; then
    phase drain_start; python3 "$H/drain_cache.py" "$CACHE" > "$OUT/drain.txt" 2>&1; phase drain_end
    sleep 5
  fi
  # PKV_BG_READ_QD: keep that many large direct reads in flight on the
  # same drive during the resume, as a weight or expert-pool load does.
  # run_contend.sh makes the file beforehand.
  BGPID=
  if [ -n "${PKV_BG_READ_QD:-}" ] && [ -f "$ROOT/bgread.bin" ]; then
    fio --name=bg --filename="$ROOT/bgread.bin" --direct=1 --rw=read \
        --bs="${PKV_BG_READ_BS:-36m}" --iodepth="$PKV_BG_READ_QD" --ioengine=io_uring \
        --time_based --runtime=3600 --output-format=json --output="$OUT/bg_fio.json" > /dev/null 2>&1 &
    BGPID=$!
    echo "bg_read bs=${PKV_BG_READ_BS:-36m} qd=$PKV_BG_READ_QD" >> "$OUT/meta.txt"
    sleep 3
  fi
  phase resume_start; client 1 same "${PKV_RESUME_RATE:-}"; R2=$?; phase resume_end
  if [ -n "$BGPID" ]; then kill -INT "$BGPID" 2>/dev/null; wait "$BGPID" 2>/dev/null; fi
  [ $R2 != 0 ] && RC=$R2
  PASS=2
  for v in ${PKV_EXTRA:-}; do
    sleep 5
    phase ${v}_start; client $PASS $v; R2=$?; phase ${v}_end
    [ $R2 != 0 ] && RC=$R2
    PASS=$((PASS + 1))
  done
  if [ "${PKV_DIGEST:-0}" = 1 ]; then
    python3 "$H/cache_files.py" digest "$CACHE" > "$OUT/cache_digest_end.txt" 2>&1
    python3 "$H/cache_files.py" compare "$OUT/cache_digest_fill.txt" "$OUT/cache_digest_end.txt" > "$OUT/cache_digest_compare.txt" 2>&1
  fi
  curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics.txt" 2>/dev/null
  curl -s "http://127.0.0.1:8001/metrics" >> "$OUT/metrics.txt" 2>/dev/null
  [ -n "${LHTTP:-}" ] && curl -s "http://127.0.0.1:$LHTTP/metrics" > "$OUT/lmcache_metrics.txt" 2>/dev/null
fi
find "$CACHE" -type f | wc -l > "$OUT/cache_dir_end.txt"
du -sb --apparent-size "$CACHE" >> "$OUT/cache_dir_end.txt" 2>&1
du -sb "$CACHE" >> "$OUT/cache_dir_end.txt" 2>&1

phase stop
if [ -n "$FR" ]; then
  kill -INT "$FR" 2>/dev/null
  for i in $(seq 1 30); do kill -0 "$FR" 2>/dev/null || break; sleep 1; done
  pkill -KILL -P "$FR" 2>/dev/null; kill -KILL "$FR" 2>/dev/null
fi
kill -INT "$SRV" 2>/dev/null
for i in $(seq 1 45); do kill -0 "$SRV" 2>/dev/null || break; sleep 1; done
pkill -KILL -P "$SRV" 2>/dev/null; kill -KILL "$SRV" 2>/dev/null
sleep 8
[ -n "$SC$NV" ] && sudo -n kill -INT $SC $NV 2>/dev/null
[ -n "$SC$NV" ] && wait $SC $NV 2>/dev/null
sudo -n chown "$(id -un):$(id -gn)" "$OUT"/*.jsonl 2>/dev/null
if [ -z "${PKV_WORKLOAD:-}" ]; then
  python3 "$H/analyze_run.py" "$OUT" > "$OUT/summary.json" 2> "$OUT/analyze.err"
fi
# A workload script writes its own tables; the report of the two passes
# does not apply to its request records.
for f in $(comm -13 <(echo "$SHM_BEFORE") <(ls /dev/shm/vllm_offload_*.mmap 2>/dev/null | sort)); do
  [ -O "$f" ] && rm -f "$f"
done
rm -rf "$CACHE"
echo "client_rc=$RC" >> "$OUT/meta.txt"
exit $RC
