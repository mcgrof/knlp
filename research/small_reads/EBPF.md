# Qualify a small-read workflow on a host NVMe namespace

Use `ebpf-window-v1` for one instrumented workload on one immutable,
page-padded file. The operator installs the collector and workload. A paper
can suggest a test. It cannot set an executable, device, file or privilege.

This adapter reads the [ebpf-syscall NVMe tracepoint format](https://github.com/SamsungDS/ebpf-syscall/blob/ef6f16958d12dd428f5b71319057189ae2f6778b/nvme_tp_monitor.c).
It measures commands visible at the host NVMe driver. Internal SSD and NAND
traffic remain unknown. The application must identify useful bytes and
report actual file requests. A generic syscall log cannot supply that
denominator.

## Qualify the host first

1. Build `make nvme_tp_monitor` at the linked revision. Retain the source
   revision, binary SHA-256, build environment, kernel, BTF support and
   logical block size. Let only the admitted collector attach the probes.
   Keep the workload, model and server unprivileged. The wrapper refuses
   root execution and never invokes sudo.
2. Use a dedicated, otherwise idle NVMe namespace with a plain local
   filesystem. Reserve it for the measured workload. Verify the file and
   mount, absence of unrelated readers, stable extents, and an allocated
   first page. Do not use a raw device as the store. Use a different
   filesystem for logs, manifests, code and the state root. The wrapper
   checks the regular file's sysfs device or partition parent, namespace
   ID and logical block size. It cannot verify isolation.
3. Set `MONITOR`, `PIN`, `DISK`, `STORE` and `OUT` in the local operator
   environment. Use an approved binary digest for `PIN`, a leaf name
   such as `nvme0n1` for `DISK`, and a new output directory for each run.
   Keep an external wall-time limit for manual runs. The supervised
   experiment profile supplies this limit for scheduled jobs.

From the knlp root, run the read-only calibration on the prepared file.

```sh
python -m research.small_reads.ebpf --monitor "$MONITOR" --sha256 "$PIN" \
  --disk "$DISK" --store "$STORE" --output "$OUT" --calibrate
```

Import the directory through `import_capture` with the operator entry below.
Replace all example values and set `namespace_exclusive` to true **only**
after confirming isolation. Add a `sha256` map with the digest of each of
`reads.jsonl`, `nvme.jsonl` and `run.json` when registering retained evidence.

```json
{
  "id": "calibration",
  "workflow_id": "synthetic",
  "format": "ebpf-window-v1",
  "path": "/srv/evidence/calibration",
  "options": {
    "disk": "nvme0n1",
    "monitor_sha256": "REPLACE_WITH_APPROVED_DIGEST",
    "namespace_exclusive": false,
    "controls": {"cache_state": "direct"}
  }
}
```

Expect two direct reads of 4,096 bytes, two useful requests of 64 bytes
and a synthetic ratio of 64. Two additional direct probes must bracket the
phase and are excluded from its totals. They check that the sensor can see
a known read on this namespace before and after the workload. They can
affect SSD cache state. Preserve the same protocol across arms.

## Run a DGraphFin storage replay

Use one existing natural-order float32 feature file from
[`write_feature_file`](../../gnn/ssd_feature_store.py) with 17 features per
node and one replica. Save fixed batches of zero-based node IDs from an
actual workload. Put the manifest on a separate filesystem. One way to
build it from a trusted reference matrix and the saved batches follows.

```python
import hashlib
import json
import numpy as np

# x is the reference matrix. batches contains ordinary Python integer IDs.
h = hashlib.sha256()
for batch in batches:
    h.update(np.ascontiguousarray(x[batch], dtype=np.float32).tobytes())
with open("replay.json", "x") as out:
    json.dump(dict(nodes=len(x), batches=batches, output_sha256=h.hexdigest(),
                   synthetic=False), out)
```

Set `synthetic` to true for generated examples. Each batch can have up to
8,192 requests. Keep the JSON below the 16 MiB input limit. Pin the
manifest and original dataset revision. Run both policies on identical
batches. Set `RUN` to a fresh parent and `MANIFEST` to the manifest path.

```sh
for policy in baseline batch_reuse
do
  python -m research.small_reads.ebpf --monitor "$MONITOR" --sha256 "$PIN" \
    --disk "$DISK" --store "$STORE" --output "$RUN/$policy" -- \
    python -m research.small_reads.feature_replay --manifest "$MANIFEST" \
      --policy "$policy" --direct || exit 1
done
```

Register each directory using the same format with `workflow_id` set to
`dgraphfin`. The baseline reads each page needed by each row. Reuse reads
each page once per batch. Both paths handle rows that cross a page and
verify the same ordered output digest. The denominator counts all requested
rows, including neighbors and repeated IDs. The older DGraphFin adapter
counts supervised seeds. Do not combine the ratios. This replay measures
the storage policy. It does not measure training convergence or reproduce
the original runner's page coalescing.

For `compare_captures`, record the actual `dataset_id`, `scope_id`,
`environment_id`, `comparison_group`, `cache_state` and `memory_limit_bytes`
in `options.controls`. Replay derives `query_id` from the manifest. Use
paired repeats, alternate order and measure untraced timing separately.
Check memory use and output quality before recommending an intervention.

### Schedule the same replay through MCP

[The paired profile template](examples/ebpf-operator.template.json)
defines fixed baseline and reuse commands. Replace all paths, hashes,
the commit and the namespace name. Pin the same immutable data and
manifest in both profiles. Only attest exclusive use after checking
isolation. Replace null comparison controls with verified values. An
unspecified control keeps the comparison inconclusive.

Call `start_experiment` with workflow `dgraphfin`, the paper's
`candidate_id` when applicable, and either `row-baseline` or
`row-batch_reuse` as the profile ID. These fixed commands use the
natural layout and run to the end of the manifest. Omit the training
parameters. The operator timeout bounds each run. Keep one stable
idempotency key per arm and repeat. Poll the job, verify it with
`get_evidence`, then pass the two result IDs to `compare_captures`.
The paper report links the trace counts to the recorded worker costs.

## Add another workflow

A qualified operator extension can include `ebpf-window-v1` in `formats`.
Use the wrapper with a fixed, reviewed command after `--`. It receives
`SMALL_READS_STORE` and `SMALL_READS_OUTPUT`. In a supervised profile,
set the wrapper's `--output` to `{output}`, use the installed interpreter,
pin the command inputs and set the profile's `output` to the same
`format`, `path` and `options` as the import entry. The application
instrumentation for a single ordered stream looks like this.

```python
from research.small_reads.ebpf import ReadTrace

with ReadTrace(workflow_id, variant, intent_definition) as trace:
    # For each useful range, before coalescing or cache reuse.
    trace.intent(byte_offset, useful_length)
    # Separately, for each file operation. Record actual completed bytes.
    trace.read(requested_bytes, returned_bytes)
    # Close the phase after all reads and a correctness check.
    trace.finish(ordered_output_sha256)
```

Use the same CPU clock domain. Keep the workload independent of the
collector's privileges. Register a precise intent definition and matched
controls. For buffered reads, document the actual warm or cold preparation.
Incomplete file reads, an absent phase footer, a missing control, trace
loss, retries, bad command pairing or invalid geometry invalidate the
import. Preserve failed runs. Without a known cache state and namespace
isolation the adapter withholds NVMe counts. Direct runs additionally
require file and device bytes to reconcile. A valid warm zero is possible.

Inspect `analysis.features`. The counts `intent_under_4096`,
`submission_under_4096` and `nvme_under_4096` use a strict less-than
threshold. Divide by `intent_requests`, `counts.file_requests` and
`counts.nvme_requests` respectively when positive. `intent_noncontiguous`
counts adjacent range transitions away from the previous end offset.
Repeats and strides also count. Inspect raw offsets and realistic
working-set size before concluding that demand is random. A high ratio
alone does not prove a latency, throughput or SSD endurance benefit.
