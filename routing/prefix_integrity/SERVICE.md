# PIA algorithm registry and MCP service

This service makes the CPU prefix-contract harness callable through one stable
interface. A new algorithm is installed as a versioned adapter registration;
the MCP tools stay unchanged. An independent evaluator runs the adapter and
stores a result with source and input identities. No language model is needed
to run the service.

The initial backend evaluates metadata and selection manifests. It does not
produce compressed KV tensors, test tensor restoration, measure model quality,
or qualify a serving connector. Existing paper adapters remain design
emulations. A completed run can have a FAIL contract verdict: execution and
scientific acceptance are separate fields.

## Install and run

Python 3.10 or newer is required. Install into a dedicated environment:

```sh
python -m pip install -r routing/prefix_integrity/requirements-mcp.txt
```

The transport is pinned to MCP SDK 1.29.0. The JSON CLI needs only
`requirements-service.txt`. This pin uses the SDK's `FastMCP` API; upgrading
the major SDK requires a fresh interoperability test.

Choose external directories for fixtures and evidence. Keep run artifacts out
of the source checkout. Create a synthetic metadata fixture and run controls:

```sh
PIA_FIXTURES=/absolute/path/to/pia-fixtures
PIA_RUNS=/absolute/path/to/pia-runs
python -m routing.prefix_integrity.service_cli \
  --fixtures-root "$PIA_FIXTURES" --artifacts-root "$PIA_RUNS" \
  init-fixture --fixture smoke
python -m routing.prefix_integrity.service_cli \
  --fixtures-root "$PIA_FIXTURES" --artifacts-root "$PIA_RUNS" \
  compare --algorithms full,query_aware,query_aware_scoped \
  --fixture smoke --budgets 8
```

The fixture has 64 synthetic tokens in 16 four-token blocks and 16 query
labels. It has no checkpoint or tensor payload. `budget_k` counts logical
blocks, not tokens or measured bytes. Some adapters retain pinned regions or
model token-level selection, so the same requested block budget does not
establish equal physical storage consumption.

Start the local stdio server from the source checkout:

```sh
python -m routing.prefix_integrity.mcp_server \
  --fixtures-root "$PIA_FIXTURES" --artifacts-root "$PIA_RUNS"
```

For clients that do not launch from the checkout, use an absolute interpreter
and set `PYTHONPATH` to the checkout. A typical MCP client configuration is:

```json
{
  "mcpServers": {
    "pia": {
      "command": "/absolute/path/to/venv/bin/python",
      "args": [
        "-m", "routing.prefix_integrity.mcp_server",
        "--fixtures-root", "/absolute/path/to/pia-fixtures",
        "--artifacts-root", "/absolute/path/to/pia-runs"
      ],
      "env": {"PYTHONPATH": "/absolute/path/to/knlp"}
    }
  }
}
```

This starts no public listener. Hosted transport and publication require
separate deployment work and validation.

## Common operations

| MCP tool | Operation |
| --- | --- |
| `list_algorithms` | List methods, capabilities and evidence kinds. |
| `describe_algorithm` | Inspect provenance, configuration, inputs and object role. |
| `list_fixtures` | List installed CPU fixtures. |
| `run_compression` | Produce the supported manifest operation; no tensor payload is generated. |
| `test_prefix_integrity` | Replay queries and repetitions through the independent evaluator. |
| `compare_algorithms` | Evaluate methods using one fixture and explicit budgets. |
| `get_evidence` | Retrieve saved metadata and artifact references after restart. |
| `get_lmcache_policy` | Return a read-only JSON report for a target model and 1–32 selector test IDs. |

Artifact references use `pia://runs/{run_id}/{name}`. MCP resource readers
check saved digests before returning JSON. Large per-query and block details
stay in artifacts rather than every tool response. Input snapshots are also
available at `pia://runs/{run_id}/fixture/{name}`.

The JSON CLI has `list`, `describe`, `list-fixtures`, `run`, `test`, `compare`
and `evidence` subcommands. Use
[`export-lmcache`](LMCACHE.md) for the same policy export as MCP. The
model name identifies the target deployment. Export never installs the
report or enables sharing. A completed scientific FAIL returns exit code
zero; inspect the result's `status` and `classification`. Execution errors and
timeouts return nonzero. UNSUPPORTED is distinct from a passing evaluation.

## Register a candidate

Supply a trusted JSON registry with `--registry /path/registry.json`.
It contains `schema_version: 1` and an `algorithms` list. Builtins are always
present; duplicate IDs are rejected. Restart after installing a reviewed
addition. Clients cannot supply a factory path, install packages, or change
registrations through an MCP tool.

Each entry specifies:

| Field | Meaning |
| --- | --- |
| `id`, `version` | Method identity and adapter revision. Use another ID to retain versions side by side. |
| `factory` | Installed Python `module:factory`, called with validated configuration. |
| `source` | Repository, revision, implementation path and optional paper URL. |
| `source_file_sha256` | SHA-256 of the installed factory module; a mismatch stops execution. |
| `evidence_kind` | `synthetic_control`, `design_emulation`, or `implementation`. |
| `object_role` | `shared_prefix`, `request_working_set`, or `continuation_state`. |
| `mode` | `selector`, `codec`, or `selector+codec`. |
| `required_inputs` | Inputs the adapter actually requires. |
| `supported_operations` | This backend requires `manifest_contract`. |
| `config_schema`, `default_config` | Self-contained JSON Schema and defaults. Unknown settings must be rejected. |

`describe --algorithm full` returns a complete entry. For an extension smoke
test, place a copy in an `algorithms` list, change its ID to `example_full`,
retain `synthetic_control`, and load that registry. The new ID works through
the unchanged tools. This qualifies registration, not a new scientific method.

For a new paper, implement the existing `PrefixAlgorithmAdapter` contract and
record the original source revision. Use `manifest()` when token selection or
layout details are needed. `BlockManifest.from_token_mask` preserves exact
retained positions for identity checks. A hand-built partial-block manifest
without positions cannot establish token-level identity; name that limit.
Do not replace required attention inputs with random values while retaining
an `implementation` label.

Only metadata, queries and explicit selected positions are supported by the
initial runner. Methods requiring tensors, attention scores, model hooks or
a device backend remain inspectable but return UNSUPPORTED. Add a separately
tested execution backend before activating those capabilities. Codec entries
can describe modeled geometry without executing their numerical codec; the
evidence must preserve that distinction.

The factory hash does not pin every transitive dependency. Pin external
packages and retain independent reference-parity evidence before calling an
implementation reference-checked. Registration metadata is a declaration,
not proof of that status.

## Evidence and execution limits

Runs separate `execution_status` from the legacy contract verdict. They retain
effective configuration, algorithm description, input identities and scope.
Failures and unsupported cases remain evidence. Artifact readback verifies
recorded hashes. This detects changed retained bytes, not an operator rewriting
both evidence and hashes.

The legacy evaluator uses declared layout and restore capabilities. Its
`artifact_stability` counters describe manifests in this backend, not tensor
bytes. `reloadable` is not an observed restoration test. A modeled SAFE
classification therefore provides no production approval.

Workers have input and resource limits and a default wall-clock limit of 30
seconds per cell. MCP evaluations are serialized. Installed adapters are
trusted operator code; the worker is not an OS security sandbox. Keep adapter
installation and review separate from evaluation.

## Qualification and workflow integration

Run the existing contract tests and the service/actual stdio client tests.
Importlib mode avoids an existing duplicate test basename:

```sh
python -m pytest --import-mode=importlib \
  tests/routing/test_prefix_integrity_*.py \
  tests/routing/test_pia_*.py \
  tests/test_prefix_integrity_library.py \
  tests/test_prefix_integrity_hisparse.py -q
```

Before integrating an automated paper workflow, verify direct-harness parity,
positive and negative controls, unsupported inputs, timeout, persisted evidence,
and extension without transport edits. Discovery proposes a candidate; a
separately admitted task evaluates an installed adapter and binds evidence to
the paper revision. Preserve failed and unsupported outcomes. A manifest PASS
does not establish quality, measured memory savings, or serving compatibility.

### When the positions match but the contents differ

[DeepSeek-V4.1-Flash §3.2.2](https://arxiv.org/html/2609.19969v1#S3.SS2.SSS2)
describes reconstructing the last 128 encoder positions on a local cache
miss. The persistent global entries survive. Truncation can change the
state of new tokens. Whether a server publishes those tokens under a
shared key is a separate question.

Generate the additional fixture with
`create_synthetic_fixture(root, "range", replay=True)` from
`routing.prefix_integrity.fixtures`. Call `test_prefix_integrity` with
`algorithm_id="deepseek_swa_replay"`, `fixture_id="range"`, `budget_k=32`
and `config={"key":"prefix"}`. Repeat with `last` and `history`.
The ordinary smoke fixture has too few tokens and returns UNSUPPORTED.

The adapter uses a fixed 512-token sequence, integer residuals, uniform
causal mixing, 20 layers and two-token global entries. It holds the
manifest fixed. Compare `metrics.identity_probe` across hit paths.
Each row gives digests for the proposed key, the complete proxy state
and its last 128 positions. A conflicting key fails exact reuse.
The history control assumes all other model and replay settings stay
fixed. It can reduce sharing. No model tensors, quantization, odd group
boundaries, decoder behavior or real publication policy are tested.
