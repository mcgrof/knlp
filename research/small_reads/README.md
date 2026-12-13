# Small reads: an MCP server for storage experiments

Ask **how many useful bytes the application needed, how many bytes it asked
files to return, and how many bytes the device actually read**. These are
three different measurements. A smaller file-read count does not establish
an NVMe improvement. In the audited Kumo cold run, batch reuse lowered
submissions while device bytes stayed unchanged.

[Start with the illustrated explanation](https://knlp.io/small-reads-mcp.html).
[Learn MCP and the research loop](https://knlp.io/auto-research.html).

This package implements a local stdio MCP server, a CLI using the same
backend, strict capture adapters, a generated CPU experiment, durable jobs,
two discovery queues, and optional Codex/Claude workers. No model is needed
for measurement, analysis, comparison, or configuration. A background model
is used only when an operator installs and selects an agent profile.

## Try it without a model or device tracer

Use Linux and Python 3.11 or newer, from the knlp repository root:

```sh
python -m venv /tmp/small-reads-venv
/tmp/small-reads-venv/bin/pip install -r research/small_reads/requirements-mcp.txt
/tmp/small-reads-venv/bin/python -m research.small_reads call calculate_amplification \
  --arguments '{"intent_bytes":64,"device_bytes":4096}'
/tmp/small-reads-venv/bin/python -m research.small_reads demo
```

The first command returns `amplification: 64.0`, explicitly labeled
`arithmetic_on_supplied_numbers`. It does not claim to measure a device.
The demo really reads generated records using `os.pread`: 16,384 bytes of
intent; 1,048,576 submitted bytes with separate page reads; 131,072 submitted
bytes with batch reuse. Both return identical record bytes. NVMe bytes are
`null`, since no device sensor ran. The device-benefit comparison correctly
returns `INCONCLUSIVE`. Timings are incidental, not a performance benchmark.

Alternatively, `make defconfig-small-reads` then `make` selects this CPU demo.
`make small-reads-workflows`, `make small-reads-demo`, `make small-reads-mcp`,
and `make small-reads-test` are explicit targets. Install dependencies in the
Python environment selected by `SMALL_READS_PYTHON`.

## Connect an MCP client

Use absolute paths for your installation. A typical client configuration is:

```json
{
  "mcpServers": {
    "small-reads": {
      "command": "/tmp/small-reads-venv/bin/python",
      "args": ["-m", "research.small_reads", "--state-root", "/srv/small-reads/state", "--operator-config", "/srv/small-reads/operator.json", "serve"],
      "env": {"PYTHONPATH": "/srv/knlp"}
    }
  }
}
```

For a first installation, copy `examples/demo-operator.json` to the operator
path. It admits only the generated CPU experiment. Without an operator file,
analysis and the inline CPU demo work; external inputs and background commands
are unavailable. This version uses local stdio, not an authenticated network
service. Client configuration syntax varies by host; the executable and argv
are the contract. The server writes protocol messages to stdout and logs to
stderr.

An MCP host connects a client, discovers tools through `tools/list`, then
invokes `tools/call`. The client can be an agent or an ordinary test program.
Here is an actual tool request after session initialization:

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"calculate_amplification","arguments":{"intent_bytes":64,"device_bytes":4096}}}
```

The SDK wraps the returned object in an MCP result, including text content
and structured content. The server supplies numbers and evidence; the agent
may turn those into a natural-language explanation. MCP does not require an
LLM inside the server. See `tests/small_reads/test_mcp.py` for a real SDK
client, including initialization, discovery, execution, resources and restart.

Every tool below is also available as:

```sh
python -m research.small_reads --state-root /srv/small-reads/state \
  --operator-config /srv/small-reads/operator.json call TOOL --arguments '{}'
```

| Purpose | Tools |
| --- | --- |
| Discover | `capabilities`, `list_workflows`, `describe_workflow`, `get_schema` |
| Configure | `get_config_contract`, `resolve_config` |
| Import and inspect | `list_inputs`, `import_capture`, `list_captures`, `analyze_capture` |
| Compare and plan | `compare_captures`, `list_recipes`, `recommend_recipes`, `plan_experiment` |
| Demonstrate and run | `calculate_amplification`, `run_cpu_demo`, `start_experiment` |
| Route paper labels and track work | `ingest_paper_queue`, `advance_paper`, `paper_work_report` |
| Discover research candidates | `enqueue_candidate`, `list_candidates` |
| Optional agent jobs | `start_candidate_assessment`, `start_workflow_implementation` |
| Jobs and evidence | `get_job`, `cancel_job`, `get_evidence` |

Saved records are also MCP resources at `smallreads://evidence/{record_id}`.
Tool schemas expose argument types. `get_schema` returns `capture`,
`candidate`, `assessment`, `workflow` or `proposal` JSON Schema.

## Workflows and measurement boundaries

| Workflow | Implemented support | What it does not establish |
| --- | --- | --- |
| Generated records | Runnable CPU demo and background profile | Device traffic or production model quality |
| DGraphFin | Force-SSD summary and ebpf-syscall phase/trace adapters | A summary alone is not NVMe evidence; changed sampling needs a quality test |
| Kumo DiskGraph | Buffered planner trace, file submission trace, extent-attributed NVMe capture; archived audit receipts | mmap-only counters are not equivalent to Buffered intent; old receipts are not freshly revalidated traces |
| MUVERA | Candidate descriptor and experiment recipes | Existing approximate/legacy storage counters do not qualify the Google MUVERA path for this measurement contract |
| Memorilla | Candidate descriptor and experiment recipes | CPU bank loading or mapping counters do not establish device amplification or decoder quality |

`readiness: supported` means the named adapters/demo exist. A hardware run
also needs an installed, qualified execution profile. Candidate workflows
cannot start experiments. `installed_run_profiles` makes that distinction
visible to clients. [DGraphFin](../../docs/gnn-dgraphfin.md),
[Kumo](../../tools/reproduce/diskgraph/README.md),
[Google MUVERA](../../benchmarks/google_muvera/README.md), and
[Memorilla](../../tools/reproduce/memorilla/README.md) retain their own runners.

**Intent is workflow-specific.** DGraphFin's existing force-SSD counter counts
supervised seed feature bytes and excludes unsupervised neighbor demand. Kumo
counts planner-requested encoded header/record ranges, including repeats;
the raw adapter also retains the distinct-byte denominator. Never compare
these denominators as if they represented the same application work.

**Device means the observed host NVMe boundary.** It does not mean NAND media
reads inside the SSD. `ebpf-syscall` is the collector project; its NVMe
tracepoint monitor is needed for device bytes. A syscall tracer alone cannot
observe all mmap faults, io_uring reads, readahead, or page-cache hits.

The normalized capture keeps submitted file bytes, measured completed file
bytes, and attributed NVMe bytes separate. Unknown is `null`; a complete warm
capture with no device reads is zero. A modeled request size is not observed
traffic. Ratios use the declared intent boundary. The analyzer withholds
observed-device ratios on incomplete captures, drops, failed/unpaired reads,
or invalid attribution. Archived audited counters retain an explicit label.

## Register existing evidence

The operator registers paths; an MCP caller supplies only an input ID.
`examples/inputs-operator.template.json` shows all adapters. Fill paths and
optional SHA-256 pins using the actual external evidence. If any pins are
provided, every consumed input file must be covered. Each file is hashed
before and after import. Never store captured data in the knlp source tree.

```json
{"input_id":"kumo-stock-cold"}
```

Pass that object to `import_capture`, then use the returned `capture_id` for
`analyze_capture` and `recommend_recipes`. Captures become immutable,
content-addressed records. Preserve the raw files externally: the store saves
the normalized result and source hashes, not copies of all raw inputs.

Adapters:

- `normalized-v1`: a complete capture conforming to the exported schema.
- [`ebpf-window-v1`](EBPF.md) joins ordered application ranges, actual file requests and attributed NVMe completions. The guide includes calibration and fixed DGraphFin replay.
- `dgraphfin-summary-v1`: `gnn/benchmark_ssd.py --out-json` output, with
  `layout` and `access` options. Smoke datasets are labeled synthetic.
- `dgraphfin-trace-v1`: `trace.phase.txt` plus `trace.jsonl` from
  [ebpf-syscall's GNN runner](https://github.com/SamsungDS/ebpf-syscall/tree/main/tools/reproduce/gnn-readamp).
  Requires valid monitor metadata and complete command/completion pairing.
  Device attribution additionally requires a qualified exclusive namespace
  assertion and exact reconciliation with application store counters.
- `kumo-directory-v1`: `intent.jsonl`, `live.json`; if `nvme.jsonl` is present,
  also `fiemap.txt` and `partition-start-sectors`. Reads are selected by
  submission inside the phase; completions may arrive after the phase ends.
  The immutable local-filesystem extent mapping must be qualified on the host.
- `kumo-receipt-v1`: existing `stack_audit.stock/reuse.passes` audit output,
  with `variant` and zero-based `pass_index`. This preserves an archived
  observation rather than inventing a new device capture.

Options can declare controls and known features. These are **operator
assertions**, not newly measured facts. Do not fill missing controls just to
make a comparison pass. The raw Kumo adapter leaves cache state unknown until
the run's actual preparation is documented.

## Encode a solution as an experiment recipe

`recipes.json` stores five inspectable intervention contracts: `page_locality`,
`page_aware_batching`, `batch_page_reuse`, `record_packing`, `bounded_prefetch`.
Each names applicability requirements, the proposed change, fixed controls,
measurements, a correctness gate, known failure modes and a decision rule.
`recommend_recipes` returns eligible, rejected or missing-evidence results.
Eligible means worth testing, not proven beneficial.

For Kumo, ask `plan_experiment` with:

```json
{"workflow_id":"kumo","recipe_id":"batch_page_reuse","parameters":{"seeds":512,"queue_depth":32},"capture_id":"RETURNED_CAPTURE_ID"}
```

The plan is saved, but does not execute code. It requires identical planner
work and returned features, equal total memory (including page cache), equal
cache preparation, separate CPU/latency accounting and paired repeats.
Fewer file submissions with unchanged NVMe bytes is `NO_PRIMARY_IMPROVEMENT`
when controls and output identity are established. Missing controls or
correctness evidence yields `INCONCLUSIVE`. A device reduction with a timing
regression is `TRADEOFF_REQUIRES_REVIEW`; an otherwise promising reduction is
`PROMISING_NEEDS_PAIRED_REPEATS`, not a statistical victory. The comparison
uses one pair; confidence intervals and model-quality studies remain separate.

DGraphFin page-aware sampling can change which neighbors are used. Exact-byte
comparison is appropriate for layout changes or query reordering, but cannot
approve changed training semantics. Run a held-out model-quality study for
that case. A recipe records this requirement; it does not implement every
optimization automatically. An execution profile identifies the actual
baseline or modified runner/revision to evaluate.

## Kconfig: a typed configuration language, with explicit semantics

`get_config_contract` reads real types, defaults, ranges, help and dependencies
from Kconfig. `resolve_config` applies schema-checked parameters, rejects
values that Kconfig silently adjusts, and saves the resolved configuration
with its digest. `start_experiment` includes that configuration in the job.
For example, Kumo `seeds:128, queue_depth:8` maps to
`CONFIG_KNLP_DISKGRAPH_SEEDS=128` and `CONFIG_KNLP_DISKGRAPH_QD=8`;
`Makefile.diskgraph` consumes those symbols. Profiles can use `{config}` or
explicit validated `{param.seeds}` arguments. Unmapped runner parameters and
unrecognized legacy preset symbols are exposed, not silently advertised as
Kconfig coverage.

DGraphFin's `seconds` is a storage harness argument (`--time`).
A 12-second smoke run is valid there. The training time limit in Kconfig
has a 60-second minimum and applies to a separate training loop.

This reduces an agent's need to infer configuration from arbitrary shell
commands. It is a constrained vocabulary, **not a complete workflow DSL**:
Kconfig cannot infer application intent, install a sensor, preserve sampling
quality, or prove that a counter measures NVMe. The workflow descriptor,
adapter, recipe and tests supply that meaning. Registering an arbitrary
Kconfig symbol does not make a new workflow executable.

## Background experiments and agent workers

`start_experiment` returns a job ID immediately. Poll `get_job`; cancel with
`cancel_job`. Jobs survive MCP disconnection and server restart. Idempotency
keys bind the request **and profile**; reusing a key for different inputs
fails. States are `QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`,
`TIMED_OUT`, `INTERRUPTED`. Dead workers are detected during subsequent reads.

Profiles are operator-installed argv lists, with workflow allowlists, bounded
wall time, log and per-file limits, optional pinned input hashes, and explicit
environment inheritance. No client-supplied shell command is evaluated. Each
job has a private working directory. A repository profile uses a detached
worktree at a full commit pin. Outputs, configuration, prompts, revisions and
hashes are retained. The operator must apply memory/aggregate-disk/CPU quotas
and retention externally; these process limits are not a security sandbox.
Run code-reading agents unprivileged and keep the privileged collector separate.

`examples/workloads-operator.template.json` demonstrates wiring the existing
DGraphFin and Kumo runners. These are installation templates, not claims of
host qualification. DGraphFin's template intentionally runs a buffered smoke
fixture. For real DGraphFin use the actual dataset and qualified NVMe wrapper.
Kumo needs its installed environment, data and tracer. Do not grant a model
sudo access to start or reconfigure collection.

`examples/agents-operator.template.json` shows optional Codex assessment and
Claude implementation profiles. Either backend supports either role through
`agent_cli.py`. Install and authenticate the CLI under the job identity, pin
its version, expose only the needed credentials through `inherit_environment`,
and validate the installed CLI's flags. The bridge uses structured outputs;
Claude's JSON envelope must contain `structured_output` and no error.
Both backends return a fixed `result_json` string envelope; the adapter
decodes it and the worker validates the actual task schema. This permits
workflow parameters that are themselves JSON Schema without assuming a
provider supports arbitrary nested schemas. Assessment tools are read-oriented;
implementation runs in an isolated checkout and can write a patch and report.
A local checkout or configured source access is needed to inspect actual code;
a URL alone does not guarantee either CLI can fetch it.

Claude supports a per-job dollar and turn limit in the adapter. Those flags
do not cap Codex spending; use provider/account limits for Codex. Both have
server wall-time limits. Authentication, provider quotas and network policy
remain installation responsibilities. Qualification tests use fake CLI
processes; live model calls have not been qualified by those tests.

## Route a paper queue

[AI Post Transformers](https://github.com/mcgrof/ai-post-transformers/blob/main/docs/research-queue.md)
labels eligible papers before editorial selection. Import the exact retained
`queue.xml`, `queue/research.json` or sectioned `queue.json` and its SHA-256.
The importer reads no remote URLs. Keep the original bytes for audit.

```sh
python -m research.small_reads --state-root "$STATE" ingest-papers \
    "$SNAPSHOT" --sha256 "$RETAINED_SHA256"
```

The matching MCP call is `ingest_paper_queue(snapshot, expected_sha256)`.
Pass the original UTF-8 text. The CLI file form avoids command line
limits. The maximum input size is 32 MiB. Import writes a durable
`routing_id` and starts zero jobs. Replaying the same bytes returns the
original receipt, including its original creation counters.

Read `routes["small random reads"]` for candidate IDs. Hand
`routes["kv cache sharing"]` to a cross-model evaluator. The two lists
can overlap. Unknown revisions stay in `needs_revision`. Old snapshots
without annotations have `labels_present: false`. Reclassify those using
retained full abstracts. Check `producer_metrics` for omissions. A later
snapshot can change the evidence digest alone. Check `content_changed`
before spending on another review. Original candidates stay immutable.

For an admitted review, call `advance_paper` with a routing ID, candidate
ID, stable operator `policy_id` and installed `assessment_profile`. Repeat
the same call to poll or resume. The policy ID identifies the evaluator
and its approval, independent of the refresh time. Failed, negative and
insufficient-evidence outcomes remain terminal for that key. Provide an
`implementation_profile` only when a proposal is also admitted. It runs
after a positive verdict and leaves a patch for independent testing.
Paper text never selects a command, policy, device or capability.

After independent qualification, [run a paired capture](EBPF.md) with
`start_experiment(..., candidate_id=...)`. `paper_work_report(routing_id)`
returns producer and import timings, review verdicts, all linked attempts,
patch sizes, test-report digests and per-run storage metrics. The worker
records queue delay, elapsed time and local CPU time including reaped
children. Provider counts and dollar costs come from recorded usage when
available. A null is unknown. Provider cache counters can overlap input
tokens. Deduplicate attempts by job ID across snapshots, and classification
passes by snapshot digest. Neither a positive label nor a completed job
establishes a device result.

## Two queues, then qualification

`enqueue_candidate` accepts a `papers` event or an `ecosystem` event; see
`examples/candidate.json`. Identity is queue + canonical source URL + pinned
revision + event kind. Duplicate delivery returns the existing candidate;
metadata changes are reported. The producer must canonicalize URLs. A new
paper version or merge commit creates a new candidate. There is no scheduler
or scraper in this package: a feeder submits discovered events.

1. `start_candidate_assessment(candidate_id, profile_id)` asks an installed
   model worker to identify the application, useful-byte boundary, storage
   path, CPU screen, missing evidence and applicable recipes. The result is
   explicitly an unvalidated agent assessment.
2. A completed `candidate` verdict permits
   `start_workflow_implementation(candidate_id, assessment_job_id, profile_id)`.
   That job must use a pinned repository. It produces a workflow descriptor,
   patch, instrumentation contract and test report.
3. The proposal stays `REQUIRES_INDEPENDENT_QUALIFICATION`, `activated:false`.
   A passing agent-written report alone never activates it. A separate runner
   must test the patch, measurement boundaries, correctness and capture errors.
4. After review/qualification, install the merged adapter and execution
   profile. An operator `workflow_registry` extension can add a workflow or
   promote an existing candidate; it cannot replace a supported entry.
   Record the installed source/registry/profile digests in the orchestration
   assignment. Then a new experiment may use it. Promotion can be automated
   by a separately qualified orchestrator policy; this server does not accept
   the proposing model's own report as that qualification.

For external formats, prefer emitting `normalized-v1`. A new custom input
format needs code in `adapters.py`, not just a JSON registry entry. Consumers
can retrieve proposal files from the local job directory and verify their
hashes through `get_evidence(job_id)`; this local server does not upload patches
or create PRs itself.

[Chores](https://chores.knlp.io/) is an optional scheduler/review framework.
A custom cron job, CI worker or research agent can make the same calls. Keep
paper and ecosystem ingestion separate from experiment admission and podcast
publication. The planned ecosystem scraper can supply PR/merge/feature events
when available; no such scraper is implemented here. Podcast generation is
not required to enqueue or test a workflow.

## Validate and operate

```sh
python -m unittest discover -s tests/small_reads -v
python -m black --check research/small_reads tests/small_reads
make check
```

Tests cover real stdio MCP calls, CLI/backend parity, durable jobs, cancellation,
timeouts, idempotency, artifact tampering, input hashes, invalid device traces,
warm-zero versus missing-device evidence, configuration dependencies, isolated
proposal worktrees and fake Codex/Claude protocol adapters. They do not assert
home deployment, real NVMe capture or live model-provider qualification.

Keep state outside the checkout with permissions suitable for local trace
paths and source material. Back it up with raw captures. Completed worktrees
remain for inspection: remove them using `git worktree remove` after archiving
evidence, then apply your retention policy to completed job directories. Do
not delete active jobs. Same-user filesystem modification is outside this
local tool's trust boundary. Scale queue/history storage beyond this initial
file-backed implementation before operating at fleet ingestion rates.
