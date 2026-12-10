# d-paged-bench

`d-paged-bench` tests the cost of moving fragmented KV state without
running a language model. It replays the same selected data through three
transfer strategies, checks every useful byte, and models how the costs
change with context length, locality, return timing and memory pressure.

The three strategies are batched descriptors, gather/scatter, and
contiguous blocks. vLLM, SGLang and MAX motivate the comparison, but this
is **not an implementation or ranking of those engines**. Real engines
combine these techniques and choose their storage backends independently.

A GPU is unnecessary for counting transfer amplification, testing host
buffer limits or measuring CPU and regular-file I/O. A GPU is necessary
to measure CUDA/HIP submission, GPU gather/scatter, PCIe transfers and
interference with inference. Keep those two claims separate. An optional
build of the native replay reads from a file straight into a DMA-BUF,
which can be host memory or GPU memory; see
[DMA-BUF destinations](#dma-buf-destinations).

## Run it

Python 3.10+ runs the projection model and produces a self-contained HTML
report. The native replay needs Linux or another POSIX system and a C++17
compiler. No model, accelerator, credentials or third-party Python
packages are required to run the benchmark.

```sh
cd tools/d-paged-bench
python3 d_paged_bench.py presets
python3 d_paged_bench.py run --preset sparse-random --out /tmp/dpaged-one
python3 d_paged_bench.py suite --out /tmp/dpaged-suite
python3 -m unittest discover -s . -p 'test_*.py'
```

Output directories must be new. Each run saves `suite.json` with all
resolved parameters, source hashes and per-event results, plus
`report.html` with selectable charts. Keep captured results outside the
source checkout. The suite is a declared sensitivity grid, not a sample
of production traffic.

Use `--summary-only` with `run` or `suite` to omit per-event output while
retaining every resolved input and aggregate metric. This keeps large
synthetic sweeps small; use the default output when debugging individual
returns. For example, 10,000 million-token sessions need no payload
allocation with `--summary-only --preset long-context
--set workload.sessions=10000 --set workload.turns=1` and the default
disabled host cache. The simulator still allocates event and bookkeeping
records. Cache-enabled runs track individual stored objects and have a
separate safety limit.

Build the native replay, then compare dense and scattered access:

```sh
python3 d_paged_bench.py build-native --output /tmp/d-paged-native
/tmp/d-paged-native --memory --bytes 16777216 --iterations 5 \
    --active-fraction 0.0625 > /tmp/dpaged-memory.json
/tmp/d-paged-native --directory /mnt/test-volume --bytes 16777216 \
    --fragment-bytes 4096 --block-bytes 65536 --iterations 5 \
    --active-fraction 0.0625 --selection random > /tmp/dpaged-warm.json
/tmp/d-paged-native --directory /mnt/test-volume --bytes 16777216 \
    --fragment-bytes 4096 --block-bytes 65536 --iterations 5 \
    --active-fraction 0.0625 --selection random --direct > /tmp/dpaged-direct.json
python3 d_paged_bench.py report --input /tmp/dpaged-suite/suite.json \
    --native /tmp/dpaged-warm.json --native /tmp/dpaged-direct.json \
    --out /tmp/dpaged-report.html
```

The report takes three more inputs, for results that were pooled from
many runs outside this tool. `--sweeps FILE` is a list of measured
sweeps of the three paths; a row has a number, such as the reads in
flight, or a name, such as a destination. `--tables FILE` is a list of
other measured tables, each with a title, a text that defines its
columns, the column heads and the rows. `--summary FILE` is the heading
and the text of the finding at the top.

`--directory` names a directory, never a raw device. The replay creates
its own exclusive temporary file and removes it. It does not overwrite
an existing file. `--source-file FILE` keeps the data instead: the file
is created and filled when it does not exist, and only read when it
does, so repeated runs skip the fill. An existing file must have the
size of the geometry, and the first checked run finds any wrong byte.
Default buffered reads measure a warm page-cache path.
`--direct` requests aligned `O_DIRECT` and fails if unsupported; it does
not silently switch back to buffered reads. It rejects known RAM-backed
filesystems. `--drop-cache-hint` is an advisory eviction request, not proof
of a cold device. A regular file with direct I/O still does not establish
that the backing device is NVMe.

### Direct reads use fresh blocks

A drive can answer a read of blocks that it has just read much faster
than a first read. On one tested NVMe drive, 256 reads of 4 KiB took
10.5 ms the first time and 2.3 ms when the same blocks were read again
within 10 ms. A benchmark that reads the same blocks in every path and
every repetition then measures which path ran just before, not the
paths. With `--direct` the replay therefore gives each path its own
copy of the data in the file, selects new fragments in each repetition
(the same ones for the three paths), and reads `--spoil-bytes` of
unrelated blocks before each timed run (32 MiB by default). The file is
three times the source size plus that scratch area.

The order of the three paths is random in every repetition
(`--order random`, from the seed), and each sample records its position
and the path that ran before it. `--order rotate` gives the fixed
rotation instead. `--reuse-blocks` restores one shared copy and one
selection for all repetitions; use it only to see how much the drive
gains from repeated reads. Every direct result also carries a
`repeat_control`: one fresh run of the descriptor path, then the same
reads three more times with nothing in between.

The read of unrelated blocks also means that the drive is busy just
before each timed run. `--idle-ms N` waits N milliseconds after it, to
measure a restore that arrives at a drive that has had no request for
that time. Report the two states apart.

### Reads in flight

By default the replay is synchronous, with one read outstanding, and
reports POSIX call counts. A build with `--uring` adds
`--io uring --queue-depth N`: the same reads go through io_uring with N
in flight. Each sample then reports the reads submitted and the
`io_uring_enter` calls; neither is a count of device commands. With
reads in flight the staged path reads the whole selection into one
staging area and scatters each read when it completes.

```sh
python3 d_paged_bench.py build-native --uring --output /tmp/d-paged-uring
for qd in 1 4 16 64; do
    /tmp/d-paged-uring --directory /mnt/test-volume --bytes 16777216 \
        --active-fraction 0.0625 --iterations 20 --direct \
        --io uring --queue-depth $qd > /tmp/dpaged-qd$qd.json
done
```

`--blockdev-stat /sys/block/DEV/stat` (or a partition's `stat` file)
adds the read requests and bytes that the block device completed
during each timed run, as `device_reads` and `device_bytes`. They show
what the block layer made of the reads: adjacent small reads into host
memory that are submitted together can merge into one request, and one
large read splits at the device's request limit. Other readers of the
same device are counted too, so use a quiet device and the median.

Run this sweep before reading a direct-I/O result. With one read at a
time, a path that issues fewer and larger reads can win although it
reads ten times the bytes; with enough reads in flight the order of the
paths reverses. The serving engines do not read one piece at a time.

### A stream of restores at an offered rate

`--pace-gib-s R --pace-seconds T` turns one path into a load: restores
of the cell's selection arrive at R GiB/s of useful bytes for T
seconds (`--pace-path descriptor`, `staged` or `block`). Arrivals are
open loop. A restore is due at its time whether or not the one before
it is done, and its time counts from when it was due, so a path that
cannot keep up shows a growing delay and an achieved rate below the
offered one. The file holds `--pace-regions` copies of the data, read
in turn. The first and the last restore are byte checked. The output
gives the achieved rate, the quantiles of the time from due, one entry
per restore and the monotonic clock value of the first due time. A
stop signal ends the stream after the restore in progress and still
prints the result. This mode makes restore traffic beside another
workload on the same drive or GPU; it measures nothing about that
workload itself.

### DMA-BUF destinations

`--dest dmabuf-heap` and `--dest dmabuf-gpu` register one DMA-BUF with
io_uring for the benchmark file and read straight into it, with no page
cache and no host staging buffer. They need `--direct`, `--io uring`
and a kernel that lets io_uring register a DMA-BUF; the tested one is
the development branch
[`2026-11-06-dmabuf-io-async-release`](https://git.kernel.org/pub/scm/linux/kernel/git/mcgrof/linux.git/log/?h=2026-11-06-dmabuf-io-async-release).
That interface can change before it reaches a release. The file system
must support these reads (XFS and ext4 on NVMe were used).

`dmabuf-heap` takes host RAM from the kernel's system heap, which
usually needs root. `dmabuf-gpu` takes GPU memory. The built-in
provider is for AMD GPUs (`build-native --gpu hip`, with the ROCm HIP,
HSA and hiprtc libraries) and exports the memory with
`hsa_amd_portable_export_dmabuf`. It ran on one 48 GiB AMD GPU, with
every selected byte checked in 82 cells; the
[result page](https://knlp.io/d-paged-bench.html) gives those cells as
the second host. With this provider `--dest gpu-via-host` builds and
has not yet run on a GPU. Another exporter can be added as a header
that defines `GpuMemory`; build with
`-DDPB_GPU_PROVIDER='"header.h"'`. The GPU memory results of the
serving host on the result page come from an NVIDIA GPU through such a
header, which is not part of this repository. The pool and the staging
area share one DMA-BUF of less than 4094 MiB.

The three paths keep their meaning, but their costs change:

| Strategy | With a DMA-BUF destination |
|---|---|
| 1. Batched descriptors | One read per fragment, in place. The tested kernel refuses a vectored read into a DMA-BUF and does not merge these reads, so a source run that fills scattered pages needs one read for each. The result field `dmabuf_vectored_read_result` records the refusal. |
| 2. Gather/scatter | Source runs are read whole into a staging area in the same DMA-BUF. One GPU kernel then scatters the fragments (`--gpu-scatter kernel`), or one device copy per fragment does (`memcpy`). With the system heap the CPU scatters. |
| 3. Contiguous blocks | Every coarse block that the selection touches is read in place. |

`--descriptor-reads single` gives the host destination the same
one-read-per-fragment rule, to tell the loss of vectored reads apart
from the DMA-BUF path itself. All selected bytes are checked after
every run; for GPU memory the pool is copied to the host for the check,
outside the timing.

```sh
python3 d_paged_bench.py build-native --gpu hip --output /tmp/d-paged-gpu
/tmp/d-paged-gpu --directory /mnt/test-volume --bytes 16777216 \
    --active-fraction 1 --iterations 20 --direct --io uring \
    --queue-depth 16 --dest dmabuf-gpu > /tmp/dpaged-gpu-dense.json
```

A GPU can take longer for the first read or the first kernel after a
time without work. The replay fills the destination before each timed
run and then reads the unrelated blocks into host memory, so a GPU
destination has had no work for some milliseconds when the run starts.
`--spoil-bytes 0` drops that read, so that the run starts right after
the fill, and `--idle-ms` then sets the time without work.
`--gpu-keepalive-us N` runs a second thread that fills 4 KiB of GPU
memory every N microseconds for the whole cell, with any destination,
so that the GPU is never without work for much longer than N. The
result reports the fills and the longest time between two of them as
`gpu_keepalive`. The CPU times of such a cell include that thread. Only
the build with the AMD provider has this option.

### The route through host staging

`--dest gpu-via-host` is the route of the tested engines, which stage
storage reads in host memory, for comparison with the reads straight
into GPU memory. It reads into
host memory exactly as `--dest host` does, with any `--io` and cache
mode, and pins that memory. When the reads of a run are complete, the
driver copies the bytes to the same offsets in GPU memory: one copy
for each read unit of the path (a run of blocks, or one fragment), then
one wait for all of them. The time of a run covers the reads and the
copies; the fields `upload_calls`, `upload_bytes` and `upload_ms` of a
sample give the copies alone. The check of the selected bytes reads
them back from GPU memory. This destination needs a build with a GPU
memory provider and no DMA-BUF support in the kernel.

```sh
/tmp/d-paged-gpu --directory /mnt/test-volume --bytes 16777216 \
    --active-fraction 1 --iterations 20 --direct --io uring \
    --queue-depth 16 --dest gpu-via-host > /tmp/dpaged-gpu-staged.json
```

That order, all reads and then all copies, is `--upload-order after`
and the default. `--upload-order pipelined` starts the copy of each
read unit when its read completes, so the copies run beside the reads
that are still in flight, and one wait for the driver ends the run. It
is the form of this route that hides the copy time behind the reads.
Of the engines in the offload study, MAX copies each block as its read
completes, and vLLM reads everything first. In this order
`upload_ms` is the time inside the copy calls plus that last wait, and
`upload_wait_ms` is the last wait alone. With `--upload-order after`,
`upload_wait_ms` is the part of `upload_ms` after the last copy call.

```sh
/tmp/d-paged-gpu --directory /mnt/test-volume --bytes 16777216 \
    --active-fraction 1 --iterations 20 --direct --io uring \
    --queue-depth 16 --dest gpu-via-host --upload-order pipelined \
    > /tmp/dpaged-gpu-pipelined.json
```

## What each path does

| Strategy | Native CPU/file replay | Projection model |
|---|---|---|
| 1. Batched descriptors | `preadv` reads contiguous source runs into scattered host buffers. Long lists split at the platform iovec limit. | Small GPU pages; CPU cost per descriptor and per batch, which overlaps the link traffic. Below a segment floor a kernel replaces the driver copies. |
| 2. Gather/scatter | `pread` reads into a staging buffer, then CPU copies scatter useful fragments. Memory mode performs the same extra copy. | Small pages; configurable direct kernel transfer or staged GPU gather/scatter with local copy traffic. |
| 3. Contiguous blocks | Read every coarse block touched by the selected fragments; preserve its contiguous destination layout. | All layers of a token block form one range. Fewer descriptors can cost extra bytes and tail allocation. |

All native paths use the same source data, selected useful fragments
and maximum bytes per read. Physical destination order is shuffled for
the fragmented paths. A seeded random selection and a clustered
selection hold the useful-byte count fixed while changing locality.
Descriptor construction, staging and data movement are timed. Setup,
buffer clearing and full useful-byte verification are outside timing.
There is one warmup per path; the timed path order is random in every
repeat. The staged CPU path is **not a GPU-kernel timing estimate**.

Native JSON contains every timed sample, wall and CPU medians, min/max,
bytes read, read amplification, syscall and descriptor counts, staging
allocation and correctness status. Five repeats are useful for a smoke
test; they do not support a production tail-latency claim. Dataset sizes
are bounded to 2 GiB in this initial native implementation to limit
accidental host-memory exhaustion; concurrent device saturation belongs
in the follow-up validation.

## Model geometry and controlled sweeps

The dense geometry is

`layers * (KV heads / tensor parallelism) * head dimension * (K bytes + V bytes)`

bytes per token per rank. `geometry.kv_bytes_per_token` overrides this
formula for compressed or latent state. `geometry.bounded_state_bytes`
adds fixed state per session, useful for a local-window component. These
are byte budgets, not an implementation of a model's attention kernel.
Tensor parallelism changes per-rank geometry; the model does not simulate
collectives or claim a multi-GPU result.
The byte override changes size only; `geometry.layers` still controls
the assumed per-page segment count. Set both for a different layout.

`layout.storage_mode=normalized` holds storage-object size independent of
GPU pages. `coupled` ties the stored unit to each path's allocation unit.
Run both. Otherwise a storage-object improvement can be misreported as a
copy-kernel improvement. The contiguous path still needs whole contiguous
blocks; grouping them into larger storage objects can add further reads.

```sh
python3 d_paged_bench.py run --preset long-context \
    --set workload.sessions=128 \
    --set workload.initial_context_tokens=1048576 \
    --set geometry.kv_bytes_per_token=890 \
    --set workload.active_fraction=0.1 \
    --set workload.selection=clustered \
    --set layout.storage_mode=normalized \
    --set layout.storage_object_tokens=256 \
    --set cache.staging_bytes=8589934592 \
    --out /tmp/dpaged-custom
```

The 890-byte setting illustrates a published compact persistent-state
size, not all of that model's live KV, local-window replay cost or serving
behavior. `active_fraction` means pages explicitly selected for this
restore. Sparse attention does not by itself authorize discarding the
unselected state. Unknown future selections may require keeping it all
recoverable.

`--config` accepts a JSON patch; `--set section.key=value` applies last.
Unknown fields fail. The built-in suite varies context, sessions, queue
depth, per-descriptor cost, kernel bandwidth, host-cache capacity and
access locality. Other independent axes are configurable for agent runs.
The suite fixes each sweep's listed axis values after applying overrides;
use separate `run` commands for a completely custom grid.

## Queue and cache model

`model.py` schedules three shared fluid servers in order: storage,
kernel launch and copying. Storage service demand is the larger of
`read_bytes / storage_bandwidth` and
`ceil(modeled_commands / queue_depth) * command_latency`. The same storage
bandwidth is shared across requests; it is not multiplied by queue depth.
This is a service-demand approximation, not a simulated NVMe controller.
It cannot recover controller scheduling, filesystem effects or device
latency tails from a single bandwidth and latency pair.

A restore proceeds through the resources in order. Different restores
can overlap; chunks within one restore do not pipeline in this model.
The native replay and the projection model therefore have different
purposes and should not be combined into one throughput ranking.

Finite staging memory and a maximum in-flight count gate admission.
Requests larger than the pool are rejected and reported, rather than
quietly assigned zero time or an unlimited buffer. Host-cache retention
has a separate byte budget. Cache hits come from identity, reuse order
and capacity; a provider's billed prompt-cache percentage is never
injected as the probability of a physical storage hit.

The trace generator keeps initial context, generated output, tool-result
growth, tool waits and user waits separate. Arrivals are open loop:
modeled delays do not slow future generated arrivals. Mutation changes
prefix identity; compaction also reduces context length. These are
synthetic scenarios, not distributions reconstructed from marginal paper
statistics. A positive prefetch-notice setting assumes advance knowledge
of a return; the default is zero. Total idle time is not a prediction of
when a user or tool will return.

The simulator models **restores only**. Store writes, write amplification,
durability, expiry, speculative-work waste, shared prefixes between
different sessions, recomputation of invalidated state and GPU inference
contention remain outside this model. A mutation scenario tests host-cache
identity and restores from a pre-existing backing store; it does not
model creating the replacement KV. A short projected restore cannot
establish that a complete offload/restore cycle fits inside a tool wait.

Default costs are editable assumptions. The 0.25 µs descriptor cost and
26 GB/s transfer rate are starting points from the
[single-host offload study](https://knlp.io/fragmented-paged-attention-copy.html).
They are not portable hardware constants. Kernel launch cost, local
bandwidth and storage parameters need calibration. Include zero-cost
and slower/faster-kernel controls before interpreting an apparent win.

Two rules keep the copy step from deciding a ranking by itself. First,
a driver moves earlier copies while the thread submits later ones. The
model therefore combines the submission time and the link time of
driver copies by the p-norm `cost.submit_overlap_norm`: 1 adds the two
times, a large value takes the longer one. The default of 3 fits the
copy rates of that study from 512-byte to 256 KiB segments;
`submit_cpu_s` reports the submission time alone. Second, the engines
that batch driver copies do not use them for small segments: vLLM 0.34
loads through a kernel below 28 KiB per segment and LMCache 0.5.8 below
32 KiB. `layout.batch_min_segment_bytes` (default 32768) makes the
batched path use the kernel cost below that size; 0 keeps driver copies
at every size, which shows the mechanism alone.
`cost.kernel_segment_us` is the GPU time per segment of a kernel that
slows down on small segments. It combines with the transfer time by
the same p-norm, because the kernel works on segments while the link
moves bytes. `cost.floor_kernel_segment_us` gives the kernel of the
batched path its own value; unset, both paths use the same kernel. The
suite sweeps all of these.

A calibration on one host (a 24 GiB NVIDIA GPU on a PCIe 4.0 x16 link,
1.51 GB moved, scattered pages, 20 trials for each cell) tested these
forms at ten segment sizes from 512 bytes to 256 KiB. The sizes 512
bytes, 2, 8, 32 and 128 KiB were used for the fits and the other five
were held out. The error is that of the modeled copy time against the
median measured time.

| Mechanism | Constants | Largest error |
|---|---|---|
| Batched driver copies, GPU to host (vLLM 0.34), fitted | 25.4 GB/s, 0.225 µs per descriptor, norm 4 | 10.1% on the held-out sizes |
| The same cells with the defaults of this tool | 26 GB/s, 0.25 µs, norm 3 | 12.2% on all ten sizes |
| The same cells with the two times added (norm 1), best constants | 30.4 GB/s, 0.18 µs | 31.4% |
| Load kernel of vLLM 0.34, host to GPU, 512 bytes to 16 KiB, fitted | 28.1 GB/s, 0.098 µs per segment, norm 2 | 6.6% on the held-out sizes |
| The same kernel with `floor_kernel_segment_us` 0.1 and the defaults | 26 GB/s, 0.10 µs, norm 3 | 7.1% |
| The same kernel with a time per segment of 0 | 26 GB/s | 80.1% (at 512 bytes) |
| Kernels of SGLang 0.5.23, host to GPU, 256 bytes to 128 KiB | 26.8 to 26.9 GB/s at every size | 3.3% with the defaults (26 GB/s, 0 µs) |

So the overlap form holds for driver copies, and a plain sum does
not. A kernel is not free on small segments in every engine: vLLM's
load kernel moves 5.2 GB/s at 512 bytes and 26.7 GB/s from 8 KiB,
while SGLang's kernels keep the link rate down to 256 bytes. The
defaults stay at 0 for both, so that no engine's kernel decides a
ranking unless the reader sets it; `floor_kernel_segment_us` 0.1 gives
the batched path vLLM's kernel as measured. Batched driver copies from
host to GPU were measured from 32 KiB only (25.4 to 26.2 GB/s), because
vLLM uses its kernel below that; the defaults are within 2% there.

## Why these workload axes

The source review is dated 8 December 2026. The presets combine published
anchors with explicitly synthetic choices; none is a population-weighted
traffic forecast.

| Evidence | What it supports; what it does not |
|---|---|
| [OpenRouter, October recap](https://openrouter.ai/data/october-2026?trk=public_post_comment-text): agentic keys account for 76% of tokens. | Repeated sessions matter. This is token share, not request share, and classification itself uses cache and input/output signals. |
| [OpenRouter, Cache is Crucial](https://openrouter.ai/data/newsletter/cache-is-crucial): September agentic output plus reasoning is about 1%; cached prompts just under 90% of total tokens. | An input/output aggregate does exist beyond the public rankings feed. It does not reveal per-request lengths or which cache tier served a hit. |
| [Context demand](https://kvcache.io/context-demand.html): the 1M bucket's traffic ratio rose from 17.2% to 59.4%, January to September. | Include million-token stress cases. Undocumented bucket boundaries and repeated input-plus-output counting do not establish that a typical request is one million tokens. |
| [Attention trends](https://kvcache.io/attention-trends.html): sparse/selected attention is the largest identified share in the October 6 snapshot. | Test access locality and density separately from retained bytes. Over a third of traffic has unresolved styles. |
| [FreeInference tool-gap analysis](https://knlp.io/kmesh.html#outlook): median gaps 3.5 s and 1.6 s in two released weeks. | Short tool-gap cases. The 69–75% figure weights result tokens arriving after at least 1 s; it is not session time. |
| [Copilot v2](https://arxiv.org/html/2608.00101v2): KV idle p50/p95 is 1.2/38 s within turns, 160/4,431 s across turns. | Separate tool loops and user resumes. A lognormal fitted to two quantiles is a sensitivity model, not the released trace. In this population user idle dominates median multi-turn session time. |
| [M365 residency v1](https://arxiv.org/pdf/2610.22863v1): 90.9% of multi-call Research sessions have a context reduction. | Test compaction and identity changes. That percentage is not a per-call compaction probability. |
| [OpenRouter's controlled prefix experiment](https://openrouter.ai/blog/tutorials/reduce-token-usage-ai-agents/): changing one first-line timestamp moved cached input from 95% to zero at unchanged input volume. | Invalidation can matter more than input length alone. This is a controlled replay on one model, not a production frequency. |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) reports 890 global-KV bytes/token; [MiMo V2.5 Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) mixes bounded local and growing global state. | Sweep bytes/token and bounded state separately. Context growth alone cannot predict storage demand. |

For a tool-heavy control, [Sutradhara v3](https://arxiv.org/html/2601.12967v3)
reports tool execution consuming 32%, 61% and 85% of final-answer response
time at the median, p90 and p99. That metric includes intermediate model
calls; it is not per-call time to first token or an entire session.
Keep this workload separate from the Copilot user-idle distribution.

## Replaying other traces

Export a seeded synthetic trace before substituting measured events:

```sh
python3 d_paged_bench.py trace --preset fast-tools --out /tmp/returns.jsonl
python3 d_paged_bench.py run --preset fast-tools \
    --trace /tmp/returns.jsonl --out /tmp/dpaged-replayed
```

Use the emitted field names and schema documented in `make_trace`.
Supply logical session and representation identities, not prompt text.
Preserve input, output and tool-result counts separately when adapting
traces. A provider-cache counter is not a physical host-cache result.
The suite records the trace hash. Keep original trace versions and
tokenizer differences with any externally reported results.

Before drawing hardware conclusions, calibrate on held-out transfer sizes
and validate prediction error against the actual copy APIs and storage
path. The existing
[paged KV harness](../reproduce/paged_kv_offload/README.md) supplies GPU copy,
serving and device-tracing tests. Preserve failures and rejected cells.
Do not choose a winning strategy by fixing its unknown costs in its favor.
