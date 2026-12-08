# SPDX-License-Identifier: MIT
"""A store that travels as 4 KiB blocks comes back as the file that
was written, decodes to the resident tensors bit for bit, reports
its decoded size apart from its packed size, and continues the
reader the same way. A bad block is an error, not a silent pass."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from research.kv_compactor import headstore as H
from research.kv_compactor import kvpath as K
from research.kv_compactor import parity as P


def _model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rope_theta=10000.0,
    )
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


def _ragged(layers, heads, n, protected):
    g = torch.Generator().manual_seed(3)
    keep = torch.rand(layers, heads, n, generator=g) < 0.4
    keep[1, 0] = torch.rand(n, generator=g) < 0.9
    keep[:, :, protected] = True
    return keep


PROTECTED = [0, 1, 29]


def _store(tmp_path, coder, rows=30):
    m = _model()
    ids = list(range(3, 3 + rows + 10))
    with torch.no_grad():
        source = K.full_prefix(m, ids[:rows])
        t = H.cut(
            source,
            _ragged(3, 2, rows, PROTECTED),
            PROTECTED,
            coder,
            K.rope_theta(m.config),
        )
    path = tmp_path / f"{coder}.safetensors"
    sha = H.save(path, t, {"coder": coder, "note": "parity"})
    return m, ids, path, sha


def test_block_table_covers_the_file_exactly():
    import random

    data = random.Random(7).randbytes(12_800)  # three full blocks and a tail
    rows = P.block_table(data)
    assert [r["length"] for r in rows] == [4096, 4096, 4096, 512]
    assert [r["offset"] for r in rows] == [0, 4096, 8192, 12288]
    assert sum(r["length"] for r in rows) == len(data)
    assert len({r["sha256"] for r in rows}) == 4


def test_blocks_reassemble_out_of_order_with_repeats(tmp_path):
    _, _, path, sha = _store(tmp_path, "k8v4r")
    source = P.BlockFile(path)
    assert len(source) > 1 and source.sha256 == sha
    data = P.restore(source, repeats=8, seed=1)
    assert data == path.read_bytes()
    assert source.reads == len(source) + 8
    assert source.bytes > len(data), "the repeated reads were not counted"
    _, meta = P.load(data)
    assert meta == {"coder": "k8v4r", "note": "parity"}


def test_a_corrupt_block_is_named(tmp_path):
    _, _, path, _ = _store(tmp_path, "k8v4r")
    source = P.BlockFile(path)
    raw = bytearray(path.read_bytes())
    at = source.table[1]["offset"] + 7
    raw[at] ^= 0x40
    path.write_bytes(bytes(raw))
    with pytest.raises(P.BlockError, match="block 1: hash"):
        P.restore(source, order=list(range(len(source))))


def test_a_short_block_is_an_error(tmp_path):
    _, _, path, _ = _store(tmp_path, "k8v4r")
    source = P.BlockFile(path)
    path.write_bytes(path.read_bytes()[:-100])
    last = len(source) - 1
    with pytest.raises(P.BlockError, match=f"block {last}: short read"):
        source.read(last)


def test_an_order_that_skips_a_block_is_refused(tmp_path):
    _, _, path, _ = _store(tmp_path, "bf16")
    source = P.BlockFile(path)
    with pytest.raises(P.BlockError, match="every block once"):
        P.restore(source, order=list(range(len(source) - 1)))


@pytest.mark.parametrize("coder", ["bf16", "k8v4r", "p4v4r"])
def test_restored_store_decodes_to_the_resident_tensors(tmp_path, coder):
    _, _, path, _ = _store(tmp_path, coder)
    report, (resident, restored) = P.check(path, dtype=torch.float32, repeats=4)
    assert report["coder"] == coder
    assert report["decode_differences"] == []
    assert P.differences(resident, restored) == []
    acc = report["accounting"]
    assert acc["decoded_dtype"] == "torch.float32"
    assert acc["decoded"] == sum(
        2 * k.numel() * 4 for k, _ in restored.layers
    )  # key and value, float32
    assert acc["cells"] <= acc["packed"] < acc["decoded"]
    assert acc["rows_held"] >= acc["cells_read"] // 2


def test_decoded_bytes_are_not_the_packed_bytes(tmp_path):
    _, _, path, _ = _store(tmp_path, "k8v4r")
    report, _ = P.check(path, dtype=torch.bfloat16, repeats=0)
    acc = report["accounting"]
    # 8-bit keys and 4-bit values in the file; 16-bit both once decoded,
    # with every head padded to the longest head of its layer
    assert acc["decoded"] > 2 * acc["cells"]
    assert acc["expansion"] > 1.0
    assert acc["decoded_dtype"] == "torch.bfloat16"


def test_differences_name_what_changed(tmp_path):
    _, _, path, _ = _store(tmp_path, "bf16")
    _, (resident, restored) = P.check(path, dtype=torch.float32, repeats=0)
    k, v = restored.layers[1]
    k[0, 0, 2, 3] += 1.0
    restored.start += 1
    out = P.differences(resident, restored)
    assert out == ["start 30 != 31", "layer 1 key: values"]


def test_reader_continues_the_same_from_both(tmp_path):
    m, ids, path, _ = _store(tmp_path, "k8v4r")
    _, (resident, restored) = P.check(path, dtype=torch.float32, repeats=2)
    out = P.continuation(m, resident, restored, ids[30:], max_new=6)
    assert out["tokens_equal"] and len(out["tokens_resident"]) == 6
    assert out["within_null"]
    assert out["logit_diff"] == 0.0


def test_command_reports_and_exits_clean(tmp_path, capsys):
    _, _, path, _ = _store(tmp_path, "k8v4r")
    assert P.main([str(path), "--dtype", "float32", "--repeats", "3"]) == 0
    import json

    report = json.loads(capsys.readouterr().out)
    assert report["blocks"] >= 1 and report["reads"] == report["blocks"] + 3
    assert report["decode_differences"] == []
