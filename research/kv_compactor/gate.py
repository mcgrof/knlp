# SPDX-License-Identifier: MIT
"""Cell scores from a small gate on the hidden states of the prefill.

The repeat pass of ``recon`` scores a cell by the largest attention
that the record, read a second time, gives it. A gate in the form of
Fast KVzip (Kim et al., 2025) predicts that score from the input of
each attention layer during the one prefill, so no second pass runs.

The gate file is safetensors with the tensors of layer ``i`` under
``"{i}.{name}"``: ``q_proj.weight``, ``q_proj.bias``, ``k_proj.weight``,
``q_norm.weight``, ``k_norm.weight``, ``b`` and ``k_base``. Each layer
projects the hidden state of a row to a few queries and one key for
every key-value head, at a small dimension. The score of a row is the
mean over its queries of the sigmoid of its own logit against a fixed
set of base keys.

``window`` gives the last rows of the document the highest score, as
the authors do: the reader asks its question right after them.
"""

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def load(path, device):
    """{layer: {name: tensor}} of a gate file."""
    layers = {}
    for key, v in load_file(str(path)).items():
        i, name = key.split(".", 1)
        layers.setdefault(int(i), {})[name] = v.to(device)
    return layers


def _rms(x, w):
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
    return w * y.to(x.dtype)


def score(p, h):
    """[heads, n] scores of one layer from its attention input h [n, hidden]."""
    dim = p["q_norm.weight"].shape[-1]
    n = h.shape[0]
    h = h.to(p["q_proj.weight"].dtype)
    heads = p["k_proj.weight"].shape[0] // dim
    q = F.linear(h, p["q_proj.weight"], p["q_proj.bias"]).view(n, heads, -1, dim)
    k = F.linear(h, p["k_proj.weight"]).view(n, heads, -1, dim)
    q = _rms(q, p["q_norm.weight"]).transpose(0, 1).transpose(-1, -2)
    k = _rms(k, p["k_norm.weight"]).transpose(0, 1)
    d = math.sqrt(dim)
    logit = torch.matmul(k, q) / d + p["b"].unsqueeze(2)
    base = torch.matmul(p["k_base"], q) / d
    s = 1 / (1 + torch.exp(base - logit).sum(2, keepdim=True))
    return s.mean(-1).squeeze(-1).float()


@contextmanager
def scoring(model, gate):
    """Score every attention layer of the forward passes inside the
    block. Yields a dict that holds {layer: [heads, n]} after a pass."""
    out = {}

    def capture(i):
        def hook(module, args, kwargs):
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            assert h.shape[0] == 1, h.shape
            out[i] = score(gate[i], h[0])

        return hook

    layers = model.model.layers
    assert sorted(gate) == list(range(len(layers))), "gate layers"
    hooks = [
        layer.self_attn.register_forward_pre_hook(capture(i), with_kwargs=True)
        for i, layer in enumerate(layers)
    ]
    try:
        yield out
    finally:
        for h in hooks:
            h.remove()


def stack(out):
    """[layers, heads, n] float32 on the CPU from the dict of ``scoring``."""
    return torch.stack([out[i] for i in range(len(out))]).float().cpu()


def window_rows(spec: str, document_rows: int) -> int:
    """Rows of a window: ``0``, a count, or a share such as ``2%``."""
    if spec.endswith("%"):
        return int(float(spec[:-1]) / 100 * document_rows)
    return int(spec)


def window(scores, protected, spec: str):
    """Give the last rows of the document the highest score of the
    document. Template rows are not document rows. Returns new scores
    and the count of rows in the window."""
    n = scores.shape[-1]
    doc = torch.ones(n, dtype=torch.bool)
    doc[list(protected)] = False
    at = doc.nonzero()[:, 0]
    count = window_rows(spec, len(at))
    scores = scores.float().clone()
    if count:
        scores[:, :, at[-count:]] = scores[:, :, at].max()
    return scores, count


def convert(src, dst):
    """Write the authors' gate file (a pickle of module state dicts that
    also holds numpy arrays) as safetensors. Only the named numpy
    constructors are allowed, so no other code runs. Returns the
    SHA-256 of the written file."""
    import hashlib
    import warnings

    import numpy as np
    from safetensors.torch import save_file

    warnings.simplefilter("ignore")
    M = np._core.multiarray
    allow = [
        np.ndarray,
        np.dtype,
        (M._reconstruct, "numpy.core.multiarray._reconstruct"),
    ]
    allow += [(M.scalar, "numpy.core.multiarray.scalar")]
    allow += [type(np.dtype(t)) for t in ("float32", "float64", "int64")]
    with torch.serialization.safe_globals(allow):
        doc = torch.load(src, map_location="cpu", weights_only=True)
    out = {}
    for i, sd in enumerate(doc["module"]):
        for name, v in sd.items():
            out[f"{i}.{name}"] = v.contiguous()
    source = hashlib.sha256(open(src, "rb").read()).hexdigest()
    save_file(out, str(dst), metadata={"source_sha256": source})
    back = load_file(str(dst))
    assert set(back) == set(out) and all(torch.equal(back[k], out[k]) for k in out)
    return hashlib.sha256(open(dst, "rb").read()).hexdigest()


if __name__ == "__main__":
    import sys

    digest = convert(sys.argv[1], sys.argv[2])
    g = load(sys.argv[2], "cpu")
    print(len(g), "layers", sorted(g[0]), "sha256", digest)
