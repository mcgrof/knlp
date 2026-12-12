# SPDX-License-Identifier: MIT
"""CPU reference for an EMO-aware gateway and vLLM runner integration.

The serving process must implement and validate the same route contract.
Stock vLLM does not apply expert masks from extra arguments. Use a unique,
server-generated ID per attempt. Serialize state changes in the scheduler.
"""

from dataclasses import dataclass
from hierarchy import LAYERS, ROUTED, WIDTH, digest, require


@dataclass(frozen=True)
class Binding:
    request_id: str
    worker: str
    pool: str
    mask_id: str
    # Immutable local column indices by layer. No mutable batch indices here.
    columns: tuple

    def fields(self, tenant_salt):
        """Use only on a verified custom backend, after finalizing the mask."""
        require(
            isinstance(tenant_salt, str) and tenant_salt,
            "missing server-side tenant salt",
        )
        return {
            "cache_salt": digest(["emo-prefix-v1", tenant_salt, self.mask_id]),
            "vllm_xargs": {"emo_pool": self.pool, "emo_mask_id": self.mask_id},
        }


class RouteTable:
    """Reference semantics for fixed masks and fully materialized prompt masks."""

    def __init__(self, layouts, owners, revision, policy):
        # layouts[worker][layer] is a list of original IDs in physical slot order.
        # owners[pool] lists legal replicas, including any qualified overflow copy.
        require(layouts and revision and policy, "missing model identity")
        self.layouts = {}
        for worker, layers in layouts.items():
            require(
                len(layers) == LAYERS
                and all(
                    len(set(row)) == len(row) >= WIDTH
                    and all(type(e) is int and 0 <= e < ROUTED for e in row)
                    for row in layers
                ),
                "bad layout",
            )
            self.layouts[worker] = tuple(
                {e: i for i, e in enumerate(row)} for row in layers
            )
        self.owners = {k: tuple(v) for k, v in owners.items()}
        self.identity = (revision, policy)
        self.active = {}

    def admit(self, request_id, pool, masks, ready_ms):
        """Take the lowest predicted wait among healthy replicas that fit the exact mask."""
        require(
            request_id and request_id not in self.active, "duplicate active request"
        )
        canonical = tuple(tuple(sorted(row)) for row in masks)
        require(
            len(canonical) == LAYERS
            and all(
                len(row) == len(set(row)) == WIDTH
                and all(type(i) is int and 0 <= i < ROUTED for i in row)
                for row in canonical
            ),
            "invalid candidate IDs",
        )
        feasible = []
        for w in self.owners.get(pool, ()):
            if w not in ready_ms or w not in self.layouts:
                continue
            layout = self.layouts[w]
            if (
                0 <= ready_ms[w] < float("inf")
                and len(layout) == len(canonical)
                and all(set(row) <= col.keys() for row, col in zip(canonical, layout))
            ):
                feasible.append((ready_ms[w], w))
        require(feasible, "no compatible healthy worker")
        _, w = min(feasible)
        columns = tuple(
            tuple(col[e] for e in row) for row, col in zip(canonical, self.layouts[w])
        )
        mask_id = digest(["emo-mask-v1", self.identity, pool, canonical])
        binding = Binding(request_id, w, pool, mask_id, columns)
        self.active[request_id] = binding
        return binding

    def packed(self, worker, scheduled, layer):
        """Expand the *current* runner order of (ID, actual token count).

        Excludes graph padding. The caller handles graph padding separately.
        Repopulate after compaction, preemption or chunked prefill.
        """
        rows = []
        seen = set()
        for rid, count in scheduled:
            b = self.active.get(rid)
            require(
                b
                and b.worker == worker
                and rid not in seen
                and type(count) is int
                and count > 0
                and 0 <= layer < len(b.columns),
                "invalid scheduled request",
            )
            seen.add(rid)
            rows.extend([b.columns[layer]] * count)
        return rows

    def finish(self, binding):
        # A stale cancel must never release a subsequent admission.
        require(self.active.get(binding.request_id) is binding, "stale release")
        del self.active[binding.request_id]
