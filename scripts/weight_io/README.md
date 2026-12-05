# Weight-loading I/O characterization

These scripts measure what reaching the weights of an open checkpoint
costs at the storage device. A reader asks for some bytes of a
safetensors shard; the file system, the page cache and the block layer
turn that into NVMe commands; the device moves some number of bytes. The
gap between the three is the subject. Each traced run reports:

- **W**, the bytes the selected unit needs (a layer, an embedding row,
  a set of INT4 neurons), computed from the shard headers;
- **F**, the bytes the reader asked the kernel for, as the reader
  reports it (`F declared`) and, with intent tracing, as the kernel saw
  it: read-family calls and memory mappings on the target file, demand
  faults and page-cache fills (`F observed`);
- **D**, the bytes the device moved for the target file's sectors inside
  the trial window, with the command count, the command size
  histogram and completion latency percentiles.

Everything is attributed by file extents and time window, so readahead,
neighbouring tensors and other tenants of the device are counted
separately and never hidden. The method and its limits are in the
docstrings of `traced_replay.py` and `replay_ranges.py`.

## Running it

The Kconfig workflow runs the whole thing from a defconfig; bulk data
(checkpoints, traces, run directories) lives under
`CONFIG_KNLP_WEIGHT_IO_ROOT`, outside Git, on the NVMe you want to
characterize.

```
make defconfig-weight-io-inventory && make   # shard headers only, no device
make defconfig-weight-io-controls  && make   # three controls replayed on the NVMe
make defconfig-weight-io-full      && make   # plus compact ranges and the GPU stage
```

The stages are `weight-io-doctor` (checks the toolchain, the device and
the interpreters), `weight-io-inventory` (pins, shard headers, byte
layout, unit selection, page-footprint projections), `weight-io-fetch`
(control checkpoints in full, verified against the hub's LFS hashes;
optionally the selected ranges of the large checkpoints),
`weight-io-tracers` (clones and builds `nvme_tp_monitor`,
`syscall_monitor` and `mmap_readamp` from the
[ebpf-syscall](https://github.com/SamsungDS/ebpf-syscall) repository),
`weight-io-matrix` (the idle-exit probe and the replay matrix),
`weight-io-gpu` (native load and decode, one BF16 and one AWQ layer
streamed through the GPU) and `weight-io-report` (metrics, tables,
projections, per-run manifests). Each is a make target and each is
resumable. The tracers attach BPF programs, so the replay stages run
them with `sudo`; the readers themselves run as you.

The replay groups: `layers` reads the first, middle and last decoder
layer of every control under `pread`, `mmap` and `O_DIRECT`, cold and
warm; `rows` reads single embedding rows of the smallest control;
`chunks` re-reads one dense layer as contiguous `O_DIRECT` chunks of
4 KiB to 1 MiB at queue depths 1 to 32; `awq` reads clustered and
scattered neuron slices of the INT4 checkpoint through a naive reader,
a per-range direct reader and a page-merging direct reader. Which
checkpoint plays which role is derived from the inventory: the
smallest embedding row, the largest unquantized layer and the
checkpoint whose config names `awq`.

## Intent tracing

With `CONFIG_KNLP_WEIGHT_IO_INTENT=y` every reader is started stopped,
`syscall_monitor` and `mmap_readamp` attach to its process id, and it
is resumed once both report attachment. The run's `intent.jsonl` is the
reader's file calls (schema `syscall-capture-v2`, one joined record per
call), `faults.jsonl` the per-file fault and page-cache tables, and
`summary.json` carries, per trial window, the read calls and bytes and
the mappings on the target file, and per run the demand-fault and
page-cache-fill bytes. For a reader these scripts wrote, observed F
equals declared F; for a third-party loader, observed F is the only F
there is. A capture can be replayed against a copy of the checkpoint
with `syscall_replayer` from the same tracer tree.

## Loading straight into GPU memory with DMA-BUF

Two scripts measure the
[fastsafetensors DMA-BUF copier](https://github.com/mcgrof/fastsafetensors/tree/2026-10-28-iouring-dma-buf),
which reads safetensors files from NVMe straight into GPU memory
through io_uring DMA-BUF fixed buffers. Both need a kernel with
io_uring DMA-BUF support and files on XFS, ext4 or a raw NVMe
namespace.

[`dmabuf_load_bench.py`](dmabuf_load_bench.py) compares the copier with
fastsafetensors' host-bounce reader, the way vLLM loads a checkpoint:
load time, drive bytes and a byte-for-byte check of every tensor.

[`dmabuf_release_bench.py`](dmabuf_release_bench.py) loads a model one
file after another and reports, per file, how long the copier spends
releasing its registration (unregistering the buffer and closing the
DMA-BUF) before it hands the tensors back. On some kernels that release
waits for an RCU grace period, about 14 ms per file. With
`--registration-file` it also times each step of a single
registration's life, from allocation to free, for buffer sizes from
64 MiB to 4 GiB.

```
git clone -b 2026-10-28-iouring-dma-buf https://github.com/mcgrof/fastsafetensors
pip install ./fastsafetensors
python3 dmabuf_release_bench.py --model /models/my-model --out load.json
```

## Read sizes of whole loaders

[`trace_intent.py`](trace_intent.py) traces complete loaders rather than
a replay: vLLM's default safetensors reader (run through
[`intent_worker.py`](intent_worker.py) with the calls vLLM makes),
fastsafetensors `nogds` and the DMA-BUF copier, and, with `--moe`,
fetches of one or eight routed experts of one layer. Each cold load runs
under `nvme_tp_monitor`, `syscall_monitor`, `mmap_readamp` and
[`load_io.bt`](load_io.bt), which records io_uring setup and the size of
each io_uring request. Every load checks the SHA-256 of each tensor it
loaded. [`analyze_intent.py`](analyze_intent.py) then reports, inside
each load's window, what the loader asked for (read calls and their
sizes, mappings, page faults, readahead fills, io_uring request sizes)
next to the NVMe command sizes.
[`inventory_sizes.py`](inventory_sizes.py) turns the inventory stage's
`inventory.jsonl` into tensor size classes and routed-expert units per
checkpoint. The results are on the
[read-size page](https://knlp.io/io-uring-dmabuf-weight-io-sizes.html).

```
python3 trace_intent.py --tools ~/ebpf-syscall --disk nvme0n1 \
    --model qwen2.5-7b=/models/Qwen2.5-7B-Instruct \
    --model moe=/models/my-moe --moe moe --out /data/intent
python3 analyze_intent.py /data/intent > intent_summary.json
python3 inventory_sizes.py stageA/inventory.jsonl > inventory_sizes.json
```

## Testing several drives

On one drive the DMA-BUF copier and the `nogds` reader load equally
fast once Linux's 128 KiB limit on ordinary NVMe commands is lifted.
Whether skipping the host copy pays off can only be seen when several
drives feed one GPU, so that the host copy has more bytes to carry.
[`multi_drive.py`](multi_drive.py) prepares that test and
`dmabuf_load_bench.py --files-at-once` runs it.

**Which hardware works.** In the kernel series, the block layer asks
the disk's driver to set up DMA-BUF I/O, and only the NVMe PCI driver
(nvme-pci) does. Every other layer refuses the registration with
`EOPNOTSUPP`:

- software RAID (md) and device-mapper volumes (LVM, dm-raid,
  dm-crypt);
- NVMe drives behind a tri-mode HBA (host bus adapter) or a RAID
  controller. The controller presents them as SCSI disks through its
  own driver, which has no DMA-BUF support, and a hardware RAID volume
  hides the drives completely. An HBA does not make the drives
  transparent to this path; it takes them out of it;
- NVMe multipath head devices. A dual-port datacenter drive reports
  several controllers, and with `nvme_core.multipath=Y`, the default
  in most distributions, the kernel puts a head device on top of the
  namespace. Boot with `nvme_core.multipath=N` to use the namespace
  directly;
- a namespace formatted with protection information (an integrity
  checksum). Choose an LBA format without metadata;
- NVMe over TCP, RDMA or Fibre Channel.

A PCIe switch, a switch backplane, a bifurcation adapter or a retimer
is transparent: each drive below it is still its own nvme-pci
controller. Because no RAID layer can be used, the loader does the
striping. Each drive gets its own XFS (or ext4, on a kernel with the
ext4 patches) file system, the shard files are spread across them,
and a model directory of symbolic links ties them together.

**Steps.**

```
# 1. Check each drive's file system. --probe registers a udmabuf (host
#    memory, no GPU) against a small file and reads it back; it needs
#    root or access to /dev/udmabuf and the fastsafetensors branch.
sudo python3 multi_drive.py check /mnt/d0 /mnt/d1 /mnt/d2 /mnt/d3 \
    --probe --json check.json

# 2. Spread the shards, balanced by bytes, and build a model directory.
python3 multi_drive.py spread --model /models/Qwen2.5-7B-Instruct \
    --to /mnt/d0 /mnt/d1 /mnt/d2 /mnt/d3 --out /models/qwen-4drives

# 3. Load it, reading four shards at once, and once more the way vLLM
#    reads on one GPU (one shard at a time).
sudo python3 dmabuf_load_bench.py --model /models/qwen-4drives \
    --files-at-once 4 --trials 3 --out four-at-once.json
sudo python3 dmabuf_load_bench.py --model /models/qwen-4drives \
    --trials 3 --out one-at-once.json
```

`check` reports, for each directory, how the drive is attached, the
largest DMA-BUF read and ordinary read command, the PCIe link (and
whether it trained below its maximum), the IOMMU mode, the path to each
GPU, and the links that several drives share. A shared link caps the
drives below it: four drives behind one PCIe Gen4 x4 uplink cannot
deliver more than about 7.9 GB/s together.

`--files-at-once N` matters with the released fastsafetensors. Its
`ParallelLoader` on one GPU asks for one shard at a time, and its
readers then keep one drive busy however the shards are spread. Readers
that return a shard while its reads are in flight, and read each
drive's files in order, let `ParallelLoader` read the next shard on
another drive meanwhile, without this option. With `--files-at-once N` the benchmark hands N
shards at a time to one `SafeTensorsFileLoader`, which submits the
reads of all N before it waits for any; the shards are ordered so that
each group comes from different drives. The GPU must hold the model
plus N shards. With tensor parallelism each rank already reads its own
shard, so spreading shards across drives helps there without this
option.

**A fair baseline.** With the IOMMU translating addresses (`DMA` or
`DMA-FQ` in the check), nvme-pci limits ordinary reads to
`dma_opt_mapping_size()`, which is 128 KiB with the kernel's IOMMU
DMA layer, while DMA-BUF reads use the drive's full command size. On
our test host that limit, not the host copy, gave the copier its
earlier 7-8% lead on one drive. Lift it
before comparing: boot with `nvme.lift_dma_opt_clamp=1` on the test
kernel branch, or with `iommu.passthrough=1`. `check` prints the
ordinary-read limit it finds.

**What to look at.** Compare each reader's GB/s with the sum of the
drives' rates and with the GPU's PCIe link. Each trial also records
`cpu_s`, the CPU time of the loading process and its threads: the
host-bounce reader spends CPU and memory bandwidth on the copy that
the copier does not. On one drive, loading a 27 GB checkpoint with the limit
lifted, both readers took 3.7-3.9 s, and `nogds` used 2.85-2.99 s of
CPU against 0.18-0.23 s for the copier. If you can, record host memory bandwidth during
the load with a counter tool such as Intel PCM or AMD uProf. When a
drive and the GPU sit below the same PCIe switch, the copier's data can
stay inside the switch, but only if the switch's downstream ports do
not redirect peer traffic to the CPU (PCIe ACS, often enabled with the
IOMMU); `lspci -vvv` shows the `ACSCtl` setting.

## What to publish

A reproducibility claim needs the device's geometry, not its identity:
`stageA/device.json` records the logical and physical block size, the
maximum command size, the segment limit, the readahead window and the
partition start. Nothing in these scripts reads a serial number or a
model string, and nothing should be added that does.
