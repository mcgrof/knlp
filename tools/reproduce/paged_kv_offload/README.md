# Paged KV cache offload: test tools

These tools measure how four inference engines move a key and value
(KV) cache that sits in scattered GPU pages to host memory and to an
NVMe drive, and how they bring it back. The engines are vLLM, LMCache
on vLLM, SGLang with its hierarchical cache (HiCache) and Modular MAX.
Each runs its own offload code on the same model, GPU and drive. The
tools record three things for every restore: what the user waits, what
the engine asked the kernel for, and what the drive received. A second
group of tools times each engine's copy step with no model and no
drive, and a third reads a raw NVMe drive straight into GPU memory
with no host memory in the path. The results are on the page
[Paged attention meets storage](https://knlp.io/fragmented-paged-attention.html).

The tools write nothing into this repository. Every script takes an
output directory, and results do not belong in knlp. Keep `PKV_OUT`
and `PKV_ROOT` outside the tree.

## Contents

1. [What you need](#what-you-need)
2. [How one run works](#how-one-run-works)
3. [The serving tests](#the-serving-tests)
4. [The copy step alone](#the-copy-step-alone)
5. [A raw drive read straight into GPU memory](#a-raw-drive-read-straight-into-gpu-memory)
6. [Analysis](#analysis)
7. [Limits](#limits)

## What you need

The serving tests need one host with a GPU and an NVMe drive, the
model `Qwen/Qwen3-4B`, and one Python environment for each engine.
The versions that ran are vLLM 0.34.0; LMCache 0.5.8 with vLLM 0.33.0
in one environment; SGLang 0.5.23, and for its `fast_file` backend a
build of the SGLang main branch at commit 96869231; and Modular MAX
26.7.0 with its open-source tiered KV connector (`kv_tier_connector`)
built and installed in the same environment. The `maxmain-*`
configurations take a nightly build of MAX main. Each script needs
only the environments of the engines it starts. The second read
stream uses `fio`.

Two tracers from [ebpf-syscall](https://github.com/SamsungDS/ebpf-syscall)
run beside every engine: `nvme_tp_monitor` records each NVMe command
of one namespace, and `syscall_monitor` records the file calls of the
serving process tree. Use its main branch at commit `ef6f169` or
later, and build it with `make`. The tracers load
BPF programs, so the scripts use `sudo -n` to start them, to stop
them and to hand their output files to the user. That is the only use
of root in the serving tests. The serving tests use ordinary file I/O
and need no special kernel. The scripts also call `curl`, `findmnt`
and `nvidia-smi`.

The raw-drive tools in `smallobj/` have other needs: an AMD GPU with
the ROCm HIP runtime, `liburing`, a spare NVMe drive that holds
nothing, and a kernel that lets io_uring register a dma-buf. They
were written against the branch
[`2026-11-06-dmabuf-io-async-release`](https://git.kernel.org/pub/scm/linux/kernel/git/mcgrof/linux.git/log/?h=2026-11-06-dmabuf-io-async-release)
at commit `a7c2fb31`.

The scripts read their settings from the environment:

| Variable | Meaning |
|---|---|
| `PKV_OUT` | Output directory of the run. Required by every driver script. |
| `PKV_ROOT` | Work directory on the drive under test. Each configuration keeps its cache in `PKV_ROOT/cache-CONFIG`, and the script removes that directory before and after the run. Required. |
| `PKV_DISK` | The NVMe namespace that holds `PKV_ROOT`, for the device tracer. Default `nvme0n1`. |
| `PKV_TRACER_DIR` | The built ebpf-syscall checkout. Required. |
| `PKV_CLIENT_PY` | A Python that has the `requests` package, for the client. Required. |
| `PKV_ENV_VLLM`, `PKV_ENV_LMCACHE`, `PKV_ENV_SGLANG`, `PKV_ENV_SGLANG_MAIN`, `PKV_ENV_MAX`, `PKV_ENV_MAX_MAIN` | Prefix of the Python environment of each engine (the directory that holds `bin/`). |
| `PKV_SESSIONS`, `PKV_FILLER_WORDS` | Number of conversations (default 12) and their length in filler words (default 9000, about 10,000 tokens). |
| `PKV_HOST_GB` | Size of the engine's host memory tier, in the GB unit of that engine (default 2). |
| `PKV_DISK_GB` | Size of MAX's disk tier in GB (default 40). The scripts set no disk limit for the other engines. |
| `PKV_GPU_KV_GIB`, `PKV_GPU_KV_TOKENS`, `PKV_MAX_UTIL` | Size of the GPU KV pool for vLLM (GiB, default 6), for SGLang (tokens, default 40000) and for MAX (fraction of GPU memory, default 0.6). On the 24 GB GPU of the published runs these gave each engine a pool of about 40,000 tokens. |
| `PKV_MODEL`, `PKV_PORT`, `PKV_MAXLEN` | Model, server port and context length. |

A `set PKV_...` message means that a required variable is missing.
The header of [`run_engine.sh`](run_engine.sh) lists the remaining
variables, which pass extra settings to one engine.

## How one run works

A *configuration* is one engine with one storage setting, for example
`vllm-fs` (vLLM with its file tier) or `sglang-nixl64` (SGLang with
its NIXL backend and 64-token pages). The header of `run_engine.sh`
lists them all. [`run_engine.sh`](run_engine.sh) runs one
configuration:

```
./run_engine.sh CONFIG OUTDIR
```

It starts the device tracer, starts the server stopped, attaches the
syscall tracer to it and lets it run. A tracer attached later would
miss worker processes. [`session_client.py`](session_client.py) then
makes two passes. The first pass sends every conversation once and
fills the tiers. The second pass sends each conversation again, so
the engine must restore it. Each conversation starts with a code that
appears nowhere else and ends with a question for that code, so an
answer with the wrong code shows a restore that returned another
conversation's state. The client records the wait for the first
token, the answer and the token counts. It records no prompt text.

A buffered engine can answer the second pass from the page cache.
For those configurations [`drain_cache.py`](drain_cache.py) syncs and
drops the cached pages of the cache directory between the passes, in
a phase of its own, so that a restore must read the drive.

The run directory then holds:

| File | Content |
|---|---|
| `meta.txt` | Configuration, engine version, server command, kernel, tracer commit, file system, queue limits of the drive, GPU and memory. |
| `phases.jsonl` | Start and end of each phase on the monotonic clock: fill, drain, resume. |
| `requests.jsonl` | One line for each request: pass, conversation, wait for the first token, total time, answer, whether the code is correct, token usage. |
| `syscalls.jsonl`, `nvme.jsonl` | The two traces. They are large. |
| `metrics.txt`, `lmcache_metrics.txt` | The engine's own counters at the end. |
| `cache_dir_after_fill.txt`, `cache_dir_end.txt` | File count and size of the cache directory. |
| `summary.json` | The report of [`analyze_run.py`](analyze_run.py): waits for each pass, file calls on cache files for each phase, and the commands the drive received. |
| `server.log`, `front.log`, `client.log` | Logs of the server, of vLLM in front of the LMCache server, and of the client. |

[`run_engines.sh`](run_engines.sh) runs several configurations one
after the other, each in its own directory under `PKV_OUT`. The
examples below assume this setup:

```
export PKV_ROOT=/mnt/test-nvme/pkv PKV_DISK=nvme1n1
export PKV_TRACER_DIR=$HOME/ebpf-syscall
export PKV_CLIENT_PY=$HOME/venv/client/bin/python
export PKV_ENV_VLLM=$HOME/venv/vllm PKV_ENV_LMCACHE=$HOME/venv/lmcache
export PKV_ENV_SGLANG=$HOME/venv/sglang PKV_ENV_MAX=$HOME/venv/max
OUT=/mnt/results/pkv
```

## The serving tests

### One returning user at a time

Twenty-four conversations are stored and then return one after the
other, so no two restores overlap. This is the plain comparison of
the four restore paths.

```
PKV_SESSIONS=24 PKV_HOST_GB=12 PKV_DISK_GB=60 PKV_OUT=$OUT/seq \
    ./run_engines.sh max-direct vllm-fs sglang-file64 lmcache-fsdirect
```

### Under load

With `PKV_RESUME_RATE=R` the second pass is open-loop: conversations
return at R per second with exponential gaps drawn from a fixed seed,
so every engine sees the same arrival times. The wait counts from the
scheduled arrival, so a slow server cannot hide its queue.
[`run_rate_blocks.sh`](run_rate_blocks.sh) repeats a set of rates in
blocks and rotates the order of the configurations from block to
block:

```
PKV_SESSIONS=24 PKV_HOST_GB=12 PKV_DISK_GB=60 PKV_OUT=$OUT/rate \
    ./run_rate_blocks.sh "4 6 8" 1 max-direct vllm-fs sglang-file64 lmcache-fsdirect
```

### Each engine at its documented settings

[`run_documented.sh`](run_documented.sh) sets what each engine's own
documentation or source recommends: two host-to-GPU copy lanes for
MAX, 32 read and 16 write threads for vLLM's file tier, the native
file adapter with direct I/O for LMCache, and the NIXL backend with
io_uring and 64-token pages for SGLang. It runs one returning user at
a time and then the rates given:

```
PKV_OUT=$OUT/documented ./run_documented.sh "4 6 8" 1
```

SGLang's page size is its `--page-size` flag, which `PKV_SGLANG_EXTRA`
passes through. The `sglang-nixl` configuration keeps SGLang's
default of one token:

```
PKV_SESSIONS=24 PKV_HOST_GB=12 PKV_DISK_GB=60 PKV_OUT=$OUT/nixl-page1 \
    ./run_engines.sh sglang-nixl
PKV_SESSIONS=24 PKV_HOST_GB=12 PKV_DISK_GB=60 PKV_OUT=$OUT/nixl-page16 \
    PKV_SGLANG_EXTRA="--page-size 16" ./run_engines.sh sglang-nixl
```

### How much host memory an engine needs

[`run_hostsize.sh`](run_hostsize.sh) runs one open-loop cell for each
pair of a configuration and a host tier size in GiB. It skips a cell
when the host has less free memory than the tier plus 12 GiB, and
notes that in `skipped.txt`.

```
PKV_OUT=$OUT/hostsize ./run_hostsize.sh 8 \
    "max-direct:3 max-direct:4 vllm-fs:4 vllm-fs:6"
```

### Host memory as a staging buffer only

LMCache and SGLang can use host memory only to stage drive I/O and
keep no copy there. For LMCache that is its documented buffer-only
mode: no eviction, and store and prefetch policies that skip the host
tier.

```
PKV_LMCACHE_EVICTION=noop \
PKV_LMCACHE_SERVER_EXTRA="--l2-store-policy skip_l1 --l2-prefetch-policy skip_l1" \
PKV_OUT=$OUT/lmcache-staging ./run_hostsize.sh 4 \
    "lmcache-fsdirect:2 lmcache-fsdirect:3 lmcache-fsdirect:4 lmcache-fsdirect:6"
```

For SGLang it is `--hicache-host-memory-mode buffer_only`.
[`run_sglang_hostmodes.sh`](run_sglang_hostmodes.sh) runs that mode
at 12 GB and then both modes at small host pools:

```
PKV_OUT=$OUT/sglang-hostmodes ./run_sglang_hostmodes.sh
```

### A second read stream on the same drive

[`run_contend.sh`](run_contend.sh) restores one conversation at a
time while `fio` keeps large direct reads in flight on the same
drive, as a weight load does. The first argument lists how many
reads the second stream keeps in flight; 0 is the run without it.
The script writes a 16 GiB file of random data into `PKV_ROOT` for
that stream and removes it at the end. `bg_fio.json` in each run
directory holds what the second stream got.

```
PKV_OUT=$OUT/contend ./run_contend.sh "0 1" \
    max-direct vllm-fs sglang-nixl64 lmcache-fsnative sglang-file64 lmcache-fsdirect
```

### Conversations that return more than once

`PKV_RESUME_ORDER` gives the conversations of the second pass in the
order they return, and one conversation may return several times.
[`run_ramcache.sh`](run_ramcache.sh) uses it to ask what a host tier
that keeps copies gains over one that only stages. Its three parts
are a working set that fits in host memory (`fit`), a working set
three times the host tier in which three conversations return seven
times each (`hot-seq`), and the same order at 4 per second
(`hot-r4`).

```
PKV_OUT=$OUT/ramcache ./run_ramcache.sh
python3 ramcache_tab.py $OUT/ramcache/hot-seq/*/*/
```

[`ramcache_tab.py`](ramcache_tab.py) splits the returns of a pass
into cold ones, the first return of a conversation that returns
several times, and its later returns. For each class it prints the
median and worst wait, and it prints the volume the drive read as a
share of one read for every return.

### A system prompt that every conversation shares

`PKV_SHARED_WORDS=N` begins every conversation with one system prompt
of N words that all of them share. `PKV_FILLER_WORDS` is then the
part that differs. [`run_sharedprefix.sh`](run_sharedprefix.sh) runs
the six configurations of the test above with half of a 9,000-word
prompt shared (`half-seq`), the same at 4 returning users per second
(`half-r4`), and with a fifth shared (`fifth-seq`). It asks how often
an engine stores the shared part, and what a return then reads from
the drive.

```
PKV_OUT=$OUT/shared ./run_sharedprefix.sh
python3 shared_tab.py $OUT/shared/half-seq/*/*/
```

[`shared_tab.py`](shared_tab.py) prints one line for each run
directory. It gives the stored volume after the first pass and the
volume read in the second pass as shares of the KV of every prompt
token, so that 1.0 means every conversation was stored, or read,
whole. It also gives the waits, the volume the drive read in the
first pass, and the engine's own counters: the prompt tokens it
found in GPU memory and took from its tiers, and what the tiers took
from host memory and from the drive (tokens for SGLang and for the
LMCache server, bytes for vLLM and MAX). The stored share comes
twice: from the drive writes, which include every other writer on
the namespace, and from the size of the stored files.
`--kv-bytes-per-token` sets the KV size of one token for another
model; the default is 147,456 bytes, Qwen3-4B in BF16.

One system prompt that every request uses stays in GPU memory, so no
tier is asked for it. `PKV_SHARED_GROUPS=G` gives the conversations
G system prompts in place of one: conversation s uses prompt s
modulo G, so two conversations that follow each other never share
one. With more prompts than the GPU holds, a conversation finds its
prompt gone from the GPU, and the tiers must deliver it. Three more
parts of `run_sharedprefix.sh` run that case, each with prompts of
4,500 words: `g6-seq` (6 prompts, one user at a time), `g6-r4` (the
same at 4 returning users per second) and `g12-seq` (12 prompts).
They run only when named:

```
PKV_OUT=$OUT/shared ./run_sharedprefix.sh g6-seq g6-r4 g12-seq
python3 shared_tab.py $OUT/shared/g6-seq/*/*/
```

### vLLM's page size and file size

[`run_vllm_pages.sh`](run_vllm_pages.sh) changes vLLM's GPU block
size (16 or 64 tokens) and the number of blocks in one stored file,
with nothing else changed, one user at a time and at one rate:

```
PKV_OUT=$OUT/vllm-pages ./run_vllm_pages.sh 4
```

### After a restart of the engine

[`run_restart.sh`](run_restart.sh) is `run_engine.sh` with one more
step: with `PKV_RESTART=1` it stops the engine after the fill and
starts it again on the same cache directory, to learn whether the
disk tier outlives the process.

```
PKV_ENGINE_SCRIPT=run_restart.sh PKV_RESTART=1 PKV_SESSIONS=12 PKV_HOST_GB=12 \
    PKV_OUT=$OUT/restart ./run_engines.sh vllm-fs sglang-file64 lmcache-fsdirect max-direct
```

### Checks on what a restore returns

Four switches of `run_engine.sh` test the restored state itself.
`PKV_LOGPROBS=1` asks for token log-probabilities, and `summary.json`
then compares the restored answer with the cold one.
`PKV_DIGEST=1` takes a SHA-256 of every cache file after the fill and
at the end. `PKV_TAMPER=1` overwrites part of every cache file with
random bytes before the second pass, to learn whether the engine
detects the damage or serves it ([`cache_files.py`](cache_files.py)).
`PKV_EXTRA="tail half"` adds two passes: the same prefix with another
closing question, and a prompt that shares only the first half of
the stored prefix. `PKV_GROW_TURNS=N` replaces the two passes with
conversations of N turns that grow each turn.

### Inference beside restores

The runs above ask what a returning user waits. This test asks what a
restore costs the requests that are already running, and how much
inference an engine keeps within fixed latency targets while it
restores a set volume of KV each second.

[`run_overlap.sh`](run_overlap.sh) starts one engine, fills its cache
with 16 conversations of about 10,100 tokens, and then runs windows of
20 seconds. Each window holds an inference load and sends returning
conversations whose KV is off the GPU, at an offered rate in GiB of
useful KV per second. There are two inference loads. The decode load
keeps a number of streams decoding long answers, which is memory
traffic. The prefill load sends new 2,000-word prompts at a set rate,
which is compute. A load level is the number of streams, or the
prompts per second.

A new prompt must be computed, so no prompt may repeat in a run. An
engine with a cache tier keeps the KV of every prompt that it has
seen, and it serves a repeated prompt from that tier much faster than
it computes one (0.03 s against 0.14 s to the first token in our
runs). The workload script gives every window its own prompt number
(`--prompt-epoch` of the client) for that reason. The table checks it
with the engine's own count: it gives the share of the tokens of the
new prompts that came from the cache, and it marks a window above 5%
with REUSED PROMPTS. The load of such a window is lighter than its
level says. The table also counts the requests that missed a target by
cause, a late first token or a gap above the target, because the two
point to different limits of the engine. It gives a second goodput
with the first-token target alone. An engine that computes a prompt of
2,000 words in one batch holds the answers that it is decoding for
the length of that batch, 0.14 s on our GPU. That is longer than the
gap target of 0.1 s, so two prompts that overlap break the gap target
with no restore at all.

The new prompts go into the cache tier of the engine as well. At a
high prompt rate they push the returning conversations out of a host
tier between two cells. `OVL_PRIME=cell` lets every conversation
return once before each cell with returns, in a window that is not
measured, so that each cell starts with the conversations in the tier.
A cell whose returns still take less than 95% of their tokens from the
cache did not keep them there, and its returns were computed again.

```sh
export PKV_ROOT=/mnt/drive-under-test/pkv PKV_CLIENT_PY=python3
export PKV_ENV_SGLANG=$HOME/envs/sglang PKV_ENV_LMCACHE=$HOME/envs/lmcache
./run_overlap.sh sglang-kernel-pf /results/overlap/sglang-kernel-pf
./run_overlap.sh sglang-direct-pfd /results/overlap/sglang-direct-pfd
./run_overlap.sh lmcache /results/overlap/lmcache
OVL_TIER=storage PKV_TRACER_DIR=$HOME/ebpf-syscall \
    ./run_overlap.sh sglang-kernel-pf /results/overlap/sglang-kernel-pf-storage
python3 overlap_curve.py /results/overlap/*/overlap.json --out-dir /results/overlap/curve
```

The methods are `lmcache` (vLLM 0.33.0 with the LMCache 0.5.8
multiprocess server), four SGLang cells (`sglang-kernel-lf`,
`sglang-direct-lf`, `sglang-kernel-pf` and `sglang-direct-pfd`: the
kernel or the direct backend, with the layer-first, page-first or
page-first-direct host layout, all at 64-token pages), and
`side-NAME`. The default keeps every conversation in host memory.
`OVL_TIER=storage` uses the configurations that read with O_DIRECT
(`lmcache-fsdirect` and `sglang-nixl64`) with 12 GiB of host memory
in each engine's staging mode: LMCache's buffer-only policies and
SGLang's `buffer_only` host mode. Host memory then holds a restore
only while it moves, so every return reads the drive.
`OVL_HOST_MODE=cache` keeps the engine's default host tier in the
storage tier. A host tier in that mode that is smaller than the
returning conversations refuses restores under this load: with
2 GiB, LMCache and SGLang took 0 to 19% of the returning tokens from
the cache and computed the rest again. `overlap-meta.txt`
in the output directory records the layout and backend that the
engine resolved, the connector that vLLM loaded and the storage
prefetch policy.
The table of the windows is `overlap.txt`, and `overlap.json` holds
the same rows for `overlap_curve.py`. An overlap run has no
`summary.json`: the report of the two passes does not apply to its
request records.

`OVL_SIZE=small` makes the returning conversations about 2,000 tokens
long in place of about 10,000. The default number of conversations is
then 80, which is the same volume of KV as 16 large ones; fewer would
stay on the GPU. At the same offered GiB/s the returns arrive five
times as often, so choose the rates by the returns each second that
you want to compare.

A `side-NAME` method measures a transport by itself. The engine
serves only the inference load, and the command in
`PKV_SIDE_LOAD_CMD` moves the restore traffic beside it on the same
GPU. The command gets the offered rate, the duration and the size of
one restore in the variables that
[`overlap_side_load_stub.py`](overlap_side_load_stub.py) documents,
and writes one JSON line per restore. The stub moves no data; it
stands in for a real transport in tests.
[`overlap_side_native.py`](overlap_side_native.py) is a real one: it
runs the paced mode of the
[d-paged-bench native replay](../../d-paged-bench/README.md), which can
read from a file straight into a DMA-BUF in GPU memory, and writes the
same lines. It takes the binary, its source file and its options from
`DPB_NATIVE`, `DPB_SOURCE_FILE` and `DPB_ARGS`. That replay serves one
restore at a time and checks the bytes of the first and the last one.

[`overlap_tab.py`](overlap_tab.py) makes one row per window. A
request counts toward goodput when its first token came within 1 s
and the 95th percentile of its gaps between tokens is at most 0.1 s;
`OVL_TTFT` and `OVL_ITL` change the two targets, and they must be the
same for every method that is compared. The row also gives the
restore volume that was offered, that completed and that completed on
time, and the returns that were late, still open, not sent or failed.
[`overlap_curve.py`](overlap_curve.py) takes, for each offered restore
rate, the load level with the largest goodput among the levels where
90% of the requests met both targets, and draws that against the
offered rate, with one panel for each load and tier. A window with no
inference load is the idle copy calibration and stays off the plot.

The test reserves a GPU; it cannot reserve the CPU, the memory or the
drive of the host. Another workload on the host changes the result: on
the test host one made the serialized control of one engine come out
3 to 7% lower, with nothing wrong in the run's own records. So the
sampler writes the CPU time of all processes of the host and the
memory in use, and each row of the table has a `host` line: the cores
that were busy, the part that the engine and the harness do not
explain, and the memory in use. A window in which other processes
used more than half a core carries the mark `OTHER LOAD`. `meta.txt`
has the busy cores and the load average from just before the engine
started. The mark asks for a look; it is not a verdict. On the test
host a steady 1.5 cores of another user's work left cells within 1%
of the same cells measured without it. The workload that moved the
control also held 20 GiB of memory and doubled the engine's start
time. So compare a method only with a control from the same run, and
give the host line beside a result.

A return is also a request: after its restore it computes its last
tokens and decodes its answer over the whole conversation, in the same
batches as the other requests. To see that cost by itself, `OVL_TIER=gpu`
runs the same returns with only 2 conversations (`OVL_SESSIONS`), whose
KV stays on the GPU, so that no return needs a restore. The loss of a
host or storage cell minus the loss of this control at the same return
rate is what the restore costs. Check the engine's counters in the
table: a control window must show hits on the GPU and none from the
host tier.

Windows without returns fill the host tier with the KV of the
background streams, and that can push the conversations out of it. So
before the first window with returns of each load, every conversation
returns once with no inference load. That window has `prime` in its
label; it is in the table, where it shows how much of each
conversation was still in the tier, and it is not on the plot or in
the calibration. `OVL_PRIME=0` leaves it out.

`OVL_TRACED=1` adds engine-side spans to a run. LMCache and vLLM send
OpenTelemetry spans to [`overlap_otlp_sink.py`](overlap_otlp_sink.py);
the span `mp.retrieve` is the copy to the GPU, with ends taken on the
transfer stream. SGLang 0.5.23 and the vLLM scheduler need a patch
for this: [`patches/`](patches) holds one for each,
and `run_overlap.sh` applies it to copies of the modules in the
output directory, never to the installed environment. It refuses a
file that is not the one the patch was made for. With tracing on, a
`bpftrace` probe also counts the driver's batched and single copy
calls per process, which shows whether SGLang's direct backend used
the batched call or its per-page fallback. Tracing costs time, so
compare a traced run with the same run untraced: `overlap_curve.py
--overhead` prints the ratio.

`OVL_SERIALIZE=1` is a control, not a mode an engine offers. With it
the patched vLLM scheduler advances no running request while a
request waits for its KV, and patched SGLang waits for the whole load
before the prefill batch. The difference between a normal run and
this control is what overlap is worth; without the control a run
shows only that overlap happened.

`OVL_ENGINE_ARGS` adds flags to the engine's process, and every
window record keeps them as the tag `engine_args`. Its first use is a
control for the prefill load. The two engines cut a long prompt into
steps of different size by default: on a GPU with 24 GiB the vLLM
0.33.0 server schedules at most 2,048 tokens in one step across all
requests (`--max-num-batched-tokens`), and SGLang 0.5.23 resolved a
chunk of 4,096 tokens for each request (`--chunked-prefill-size`), so
it computes a prompt of 2,250 tokens in one step. A run with
`OVL_ENGINE_ARGS="--chunked-prefill-size 2048"` for SGLang, or
`"--max-num-batched-tokens 4096"` for vLLM, shows whether a difference
between the engines under a prefill load comes from that step size or
from the way each engine restores KV.

`python3 -m unittest test_overlap` checks the client, the table and
the curve against [`overlap_mock_server.py`](overlap_mock_server.py),
which streams tokens with no model. That proves the clock, the marks
and the arithmetic. It proves nothing about an engine or a GPU.

## The copy step alone

The scripts in [`gather/`](gather/) move the KV cache of one sequence
between a GPU pool with scattered pages and host memory, with each
engine's own copy code. No model runs and no drive is used, so the
result is the cost of the copy step alone.
[`bench_block.py`](gather/bench_block.py) gives the references: one
contiguous copy (what the GPU link carries), one copy for each large
block of all layers, and a gather inside GPU memory.
[`bench_vllm.py`](gather/bench_vllm.py),
[`bench_lmcache.py`](gather/bench_lmcache.py) and
[`bench_sglang.py`](gather/bench_sglang.py) call the classes and
kernels that the engines call.

```
PKV_OUT=$OUT/copy ./gather/run_gather.sh
```

Each test writes `TEST.jsonl`, with one line for each cell: engine,
mechanism, direction, page size, number of pieces, the time of each
trial, the rate, and whether the bytes were compared after the copy.
Under tensor parallelism over 8 GPUs each GPU holds one of the 8 KV
heads of this model, so every piece is 8 times smaller.
`GATHER_HEADS=1` gives those piece sizes on one GPU:

```
GATHER_HEADS=1 GATHER_SEQ_TOKENS=81920 PKV_OUT=$OUT/copy-one-head \
    ./gather/run_gather.sh
```

`GATHER_CELLS_vllm`, `GATHER_CELLS_sglang` and `GATHER_CELLS_lmcache`
replace a test's list of page sizes; `gather/gcommon.py` describes
the form. `GATHER_SEED` sets the seed that chooses the scattered
pages of every test, and each output line carries it.

### The copy path that LMCache chooses

`bench_lmcache.py` runs two tests. The `primitive` test calls
LMCache's block transfer kernel directly, so it gives the cost of
that kernel. The `dispatcher` test calls what the LMCache 0.5.8
server calls for each store and each retrieve,
`transfer_kv_per_object_group`. That function chooses the copy path:
a batched driver copy between the pinned host objects and the pages
when a per-layer block is at least 32 KiB and the layout, the build
and the driver allow it, and the kernel through a GPU staging buffer
otherwise. The test builds the cache context with the server's
factory, takes the host objects from the server's allocator, and
passes the block numbers as the server's handlers do. It hands the
context tensors of its own process, where the server maps the
engine's tensors from another process. It does not start the server,
and it does not measure a copy that runs beside inference.

Each cell runs the call three ways. `auto` is the call as the server
makes it. `forced_kernel` withholds the host list of block numbers,
which is LMCache's own way to keep the kernel. `forced_direct` sets
the 32 KiB floor to zero in the test process; a shape that LMCache's
native check refuses gives a skipped line. Each output line names
the branch of the dispatcher that ran and the native entry points
that it called. It gives three times for each trial: until the call
returned, until the GPU finished, and between two GPU events on the
context's stream. The order of the three cases rotates from trial to
trial. Outside the timed part, the test compares every byte after a
store and after a load, checks that the unused pages of the pool and
two guard objects did not change, and repeats the load with a prefix
that must stay as it was. A check that fails marks the line.

A per-layer block of this layout is block tokens x heads x 2 x head
dimension x 2 bytes, with K and V in one plane. With the 8 KV heads
of the model, blocks of 4, 8 and 16 tokens are 16, 32 and 64 KiB:

```
GATHER_TRIALS=20 GATHER_LMCACHE_TESTS=dispatcher \
GATHER_DISPATCH_CELLS=4:256,8:256,16:256 \
PKV_OUT=$OUT/copy-dispatch ./gather/run_gather.sh lmcache
```

A cell is block tokens, a colon, and the tokens of an LMCache chunk.
Other head counts give the widths next to the floor: 7 heads with
8-token blocks give 28 KiB and 9 heads give 36 KiB, and 15 or 17
heads with 4-token blocks give 30 or 34 KiB. `GATHER_SEQ_TOKENS`
keeps the volume near 1.5 GB and must be whole chunks.
`GATHER_SEEDS` repeats the scattered cells with each seed of a list:

```
GATHER_HEADS=7 GATHER_SEQ_TOKENS=11776 GATHER_TRIALS=20 \
GATHER_SEEDS=1,7,19,41,97 GATHER_LMCACHE_TESTS=dispatcher \
GATHER_DISPATCH_CELLS=8:128,8:256,8:512 \
PKV_OUT=$OUT/copy-dispatch-28k ./gather/run_gather.sh lmcache
```

`GATHER_LMCACHE_CASES` limits the cases, and `GATHER_PATTERNS` the
page patterns. With `GATHER_DEVICE=cpu` and no GPU, the dispatcher
test runs through LMCache's CPU context. That checks the test's own
logic and gives no copy rate of a GPU.

### The size, layout and submission of SGLang's copies

`bench_sglang.py` runs four cells of SGLang 0.5.23's HiCache, named
by host layout and copy backend: `page_first / kernel` (the default),
`layer_first / kernel`, `layer_first / direct` and
`page_first_direct / direct`. The two layer-first cells differ only
in the backend. The two page-first cells differ in the host layout
too. The kernel backend moves token rows with a GPU kernel. The
direct backend of the layer-first layout makes one PyTorch copy for
each run of tokens that are adjacent in host memory and in the GPU
pool, for each K or V layer. The direct backend of the
page-first-direct layout gives the driver one entry for each page,
layer and K or V in a batched call, and does not join adjacent
pages. It makes one copy for each entry instead when the build, the
driver, the runtime or the stream does not allow the batched call.

The placement of the sequence's pages in the GPU pool decides how
long those runs are. `GATHER_PATTERNS` names the placements of a
run: `contiguous` (adjacent pages), `clustered` (runs of
`GATHER_CLUSTER_PAGES` adjacent pages, 8 unless set, at random
places) and `scattered`. The default is `contiguous,scattered`.
`GATHER_SEEDS` repeats the clustered and the scattered placement
with each seed of a list:

```
GATHER_TRIALS=20 GATHER_PATTERNS=contiguous,clustered,scattered \
GATHER_SEEDS=1,7,19,41,97 GATHER_CELLS_sglang=1,16,64,128 \
PKV_OUT=$OUT/copy-sglang ./gather/run_gather.sh sglang
```

`GATHER_HEADS=1 GATHER_SEQ_TOKENS=81920` runs the same cells with
the row size of one KV head and the same volume. That is the size
of a copy on one GPU of an 8-way split, on one GPU; it is not a run
on 8 GPUs. `GATHER_SGLANG_COMBOS=layer_first/direct` limits a run to
the cells it names, and `GATHER_CELL_BUDGET_S` ends a slow cell: it
starts no new seed after that many seconds and writes a skipped line
for each seed it left out.

Each line is one cell, placement, seed and direction. It gives the
time of the transfer alone with the indices prepared before, the
time until the calls returned, the time between two GPU events on
the transfer stream, the time of the controller's index preparation
alone, and the time of preparation and transfer in one span. For the
direct cells the time until the calls returned holds the walk over
the indices, the building of the copy entries and their submission;
SGLang's code does not expose these apart. A line also gives the
copy entries that the index lists imply by the rules of SGLang's
source: their number, the smallest, median, 95th percentile and
largest size, a histogram by size class, the number of batched
calls, and the run lengths, with K and V counted apart as SGLang
moves them. It says whether the batched driver copy can run, and
names the fallback and its reason when not. It lists the SGLang
functions that the host pool called, the streams, the time to build
the two pools, the pinned host memory, the GPU staging buffer of the
staged store, and the GPU memory that one transfer allocated.

Outside the timed part every GPU token row and every host row has a
fill value of its own. The test compares every byte of the sequence
after a store and after a load, and checks that all other host rows
and GPU rows did not change. A check that fails marks the line. A
last pass for each cell, not timed, runs a store and a load of the
first `GATHER_PROFILE_PAGES` pages (64 unless set) under
`torch.profiler` and writes one line for each direction with the
CUDA calls of the calling thread and the driver-copy and kernel
records of the GPU. That tells a driver copy from a kernel launch.
It does not tell which unit of the GPU carried out a driver copy,
and one record is not one transfer on the bus. The same line gives
the time of SGLang's copy functions on the calling thread and the
time inside the CUDA calls; the difference is the walk over the
indices and the building of the entries, as the profiler slows them.

## A raw drive read straight into GPU memory

The tools in [`smallobj/`](smallobj/) test the drive side of a path
with no host memory tier and no engine.
[`restore_bench.c`](smallobj/restore_bench.c) reads one stored
conversation from a raw NVMe namespace into scattered places of one
buffer that io_uring has registered: GPU memory exported as a
dma-buf, a system-heap dma-buf, or an ordinary host buffer. It reads
in pieces of one size with a set number in flight, and then compares
every piece with the drive. [`dmabuf_qd.c`](smallobj/dmabuf_qd.c)
moves whole objects at a fixed queue depth, and
[`regcycle.c`](smallobj/regcycle.c) times one register, read and
release cycle. Each source file gives its build command.

### These tools overwrite a drive

`restore_sweep.sh`, `dmabuf_sweep.sh` and `classic_sweep.sh` write to
a raw NVMe namespace. Each one saves the first `WIN_GIB` GiB of the
drive to the output directory, fills that window with random data,
runs its cells, writes the saved window back and compares its
SHA-256. **Use a spare drive that holds nothing. Do not use a drive
with a file system, a partition table or data that you need, and
never the system drive.**

You must name the drive three times: its serial number as the first
argument, its `/dev/disk/by-id` path as the second, and the same
serial in the environment variable `PKV_RAW_SPARE_SERIAL`. The
scripts stop when these do not agree, and the C tools check the
serial again against the device they opened.
[`raw_nvme_guard.py`](smallobj/raw_nvme_guard.py) runs before and
after each sweep. It refuses a drive that has partitions, a signature
that `wipefs` or `blkid` finds, a mount, a swap entry, an `/etc/fstab`
entry, holders or an open handle, and a namespace that is not below a
PCI controller bound to the `nvme` driver. It cannot prove that a
drive is empty: data with no signature looks like a spare. A site
with a stricter check can point `GUARD` at it; it must print JSON
with a `device` field.

If a sweep stops before it restores the window, `window-before.bin`
stays in the output directory. Write it back by hand:

```
sudo dd if=window-before.bin of=$DEV bs=16M oflag=direct conv=fsync
```

`regcycle_run.sh` and `release_delay.sh` only read the drive.

### The sweeps

```
export PKV_RAW_SPARE_SERIAL=SERIAL
DEV=/dev/disk/by-id/nvme-MODEL_SERIAL

# Restore one conversation in place, by piece size and reads in flight.
./smallobj/restore_sweep.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/restore

# The piece sizes of one GPU of an 8-way split.
PIECES="8192 32768 2359296 4718592" \
    ./smallobj/restore_sweep.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/restore-split

# The store direction: scattered GPU pages straight to the drive.
RESTORE_DIR=write ./smallobj/restore_sweep.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/store

# A second read stream of 36 MiB reads beside the restore.
BG_DEPTHS="0 1 4" ./smallobj/restore_sweep.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/restore-bg

# One read at a time, with a known delay before each submit.
PIECES=32768 DEPTHS=1 PATTERNS=scattered REPEATS=10 \
    SUBMIT_DELAYS="0 1000 2000 4000 8000" \
    ./smallobj/restore_sweep.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/restore-delay

# Whole objects at a fixed queue depth: registered buffers, then fio.
./smallobj/dmabuf_sweep.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/objects-dmabuf
./smallobj/classic_sweep.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/objects-fio

# Register, read, release cycles, and a vectored read into a dma-buf.
./smallobj/regcycle_run.sh $PKV_RAW_SPARE_SERIAL $DEV $OUT/regcycle
```

A sweep directory holds `cells.jsonl` with one line for each cell
(times of each repeat, the median, CPU time of the process, I/O
errors and the byte comparison), the block-layer counters before and
after each cell (`CELL.stat0`, `CELL.stat1`), `meta.txt` with the
kernel, the queue limits and the link speed of the drive, and
`status.txt`, which ends with `restored_and_verified` and `done`.
`classic_sweep.sh` writes one fio report for each cell in place of
`cells.jsonl`. These files name the drive by its kernel name and its
geometry, not by its model or serial number. The two sweeps with
registered buffers also save the kernel log before and after, which
is the whole log of the host.
[`summarize.py`](smallobj/summarize.py) reduces the two object sweeps
to one CSV on standard output, and
[`cmp_kernels.py`](smallobj/cmp_kernels.py) compares the sweeps of
two kernel builds.

## Analysis

[`tab.py`](tab.py) prints one JSON line for each capture under an
output directory: the median and worst wait, the volume and the
number of reads on cache files, the time inside read calls, and each
engine's own counters for its copy and storage steps.
[`show.py`](show.py) prints one `summary.json` in a readable form.

```
python3 tab.py $OUT/seq
python3 show.py $OUT/seq/vllm-fs/summary.json
```

Two scripts read the device trace of a run directory.
[`dev_read_busy.py`](dev_read_busy.py) gives the time in which at
least one read command was outstanding in the restore pass, the rate
in that time and the mean number of commands in flight. It is the
only drive figure for an engine whose reads are not read calls, such
as SGLang with NIXL and io_uring.
[`dev_split_streams.py`](dev_split_streams.py) separates the
engine's reads from those of a second stream by the blocks the
engine wrote during the fill, and gives the rate of each while the
engine reads.

```
python3 dev_read_busy.py $OUT/seq/sglang-nixl64
python3 dev_split_streams.py $OUT/contend/bg1/*/
```

Before the first capture on a host, check the tracers.
[`tracer_control.py`](tracer_control.py) performs a fixed list of file
operations under both tracers and compares the captures with its own
ledger. It exits with status 0 when every operation appears once and
the direct reads and writes reach the drive byte for byte.

```
python3 tracer_control.py --dir $PKV_ROOT/control \
    --tracers $PKV_TRACER_DIR --out $OUT/tracer-control
```

## Limits

Every result from these tools so far comes from one GPU in each host
and from consumer NVMe drives. The tests of an 8-way split run one
GPU with the piece sizes of one of eight; they do not run 8 GPUs. The
model is one model, Qwen3-4B with a BF16 cache, and the engines are
the versions named above: an engine can change its page size, its
file layout or its copy path in the next release.

The device tracer records the whole namespace. Its figures are an
upper bound on what the engine caused, so run on a drive with no
other traffic. The file-call figures count only files under the
configuration's cache directory.

The raw-drive tools use the io_uring dma-buf interface of one
development kernel branch. That interface can change before it
reaches a release. The `gpu` kind needs an AMD GPU; the `heap` and
`host` kinds need no GPU, but the tools still link against the HIP
runtime.

These files are the harness that took the measurements, with the
paths of the test hosts replaced by environment variables and a few
output names changed. After that change, four configurations ran
again with this copy on the serving host, one returning user at a
time: `vllm-fs`, `sglang-nixl64`, `max-direct` and `lmcache-fsdirect`.
They gave the waits of the page. One small `restore_sweep.sh` ran on
the raw-device host with the guard of this directory, with no byte
mismatch and with the window restored. The other scripts were not
run again after the change.
