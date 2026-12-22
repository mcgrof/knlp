# SPDX-License-Identifier: GPL-2.0
"""DeepSeek-V4.1-Flash sections 3.2.2 and 4.2.1, scalar CPU design probe.

The global entries stand for pairs of token positions. Uniform causal
attention and integer residuals replace learned projections. This tests
identity under hypothetical publication policies, never tensor accuracy.
"""

from itertools import accumulate
from .adapters import FullAdapter
from .registry import digest

WINDOW = 128
TOKENS = tuple(range(512))
HITS = (126, 128, 130, 132, 254, 256, 258, 382, 384, 386)
PATHS = [()] + [(h,) for h in HITS] + [(130, 384), (256, 384)]


def extend(tokens, hit=0, saved=None, replay=WINDOW, local_state=None):
    """Retain global pairs before hit. Regenerate local states from start."""
    if hit % 2 or not 0 <= hit <= len(tokens) or len(tokens) % 2:
        raise ValueError("partial compression group")
    start = hit if local_state is not None else max(0, hit - replay)
    x = [((t * 37 + 13) % 101) * 65536 for t in tokens[start:]]
    result = {}
    for layer in range(20):
        # The first two layers are local. Each following group of six
        # reads the global pairs formed at the start of the group.
        if layer in (2, 8, 14):
            prefix = saved[layer][: hit // 2] if hit else ()
            if len(prefix) != hit // 2:
                raise ValueError("missing cached pairs")
            suffix = tuple(
                (x[i] + x[i + 1]) // 2 for i in range(hit - start, len(x), 2)
            )
            result[layer] = prefix + suffix
            global_sum = list(accumulate(result[layer], initial=0))
        previous = [] if local_state is None else local_state.get(layer, [])
        if local_state is not None:
            local_state[layer] = (previous + x)[-WINDOW:]
        local = list(accumulate(previous + x, initial=0))
        out = []
        for end, value in enumerate(x, 1):
            pos = len(previous) + end
            left = max(0, pos - WINDOW)
            mean = (local[pos] - local[left]) // (pos - left)
            pairs = (start + end) // 2
            if layer >= 2 and pairs:
                mean = (mean + global_sum[pairs] // pairs) // 2
            out.append(value + mean)
        x = out
    return result


def simulate(tokens, path, replay=WINDOW, *, intact=False):
    state = {} if intact else None
    saved = None
    hit = 0
    for stop in (*path, len(tokens)):
        if stop <= hit:
            raise ValueError("hits must advance")
        new = extend(tokens[:stop], hit, saved, replay, state)
        if saved and any(new[k][: hit // 2] != v for k, v in saved.items()):
            raise ValueError("cached global state changed")
        hit, saved = stop, new
    return saved


class BoundedReplay(FullAdapter):
    name = "deepseek_swa_replay"

    def __init__(self, key="prefix"):
        self.cache_key_fields = {
            "prefix": ("prefix_hash",),
            "last": ("prefix_hash", "last_hit"),
            "history": ("prefix_hash", "replay_history"),
        }[key]
        self.key = key

    def identity_probe(self, identity):
        prefix = digest(TOKENS)
        if (
            identity.prefix_hash != prefix
            or identity.num_blocks * identity.block_size != len(TOKENS)
        ):
            raise ValueError("expected the 512-token synthetic range fixture")
        records = []
        for path in PATHS:
            extra = {"prefix": (), "last": path[-1:], "history": path}[self.key]
            blob = simulate(TOKENS, path)
            if simulate(TOKENS, path, intact=True) != simulate(TOKENS, ()):
                raise ValueError("intact continuation differs from cold")
            records.append(
                dict(
                    hits=list(path),
                    key=digest([prefix, extra]),
                    payload=digest(blob),
                    final_128=digest({k: v[-64:] for k, v in blob.items()}),
                )
            )
        return records
