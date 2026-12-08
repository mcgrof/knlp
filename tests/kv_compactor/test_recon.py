# SPDX-License-Identifier: MIT
"""Source-only row selection scored by a reconstruction pass, on toy
data and a tiny random Qwen3: the score equals an explicit attention
calculation and the reader's own attention weights, the kept rows are
exact source rows at a fixed budget, and saved rows replay under the
strict validator, which refuses missing fields, changed logits and a
consumer that reads a source."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")

from safetensors.torch import load_file, save_file

from research.kv_compactor import diag as D
from research.kv_compactor import kvpath as K
from research.kv_compactor import recon as RC
from research.kv_compactor import replay as RP


def _model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
        rope_theta=10000.0,
    )
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    m.requires_grad_(False)
    return m


def test_score_is_the_explicit_attention_calculation():
    torch.manual_seed(1)
    heads, group, n, t, d = 3, 2, 7, 5, 4
    q = torch.randn(heads * group, t, d)
    keys = torch.randn(heads, n + t, d)
    scaling = d**-0.5
    got = RC.attention_scores(q, keys, n, scaling)
    want = torch.zeros(heads, n)
    for h in range(heads):
        for g in range(group):
            for i in range(t):
                # appended token i sees the source and appended rows 0..i
                seen = n + i + 1
                logits = [
                    sum(float(q[h * group + g, i, c] * keys[h, j, c]) for c in range(d))
                    * scaling
                    for j in range(seen)
                ]
                z = sum(math.exp(x) for x in logits)
                for j in range(n):
                    want[h, j] = max(want[h, j], math.exp(logits[j]) / z)
    assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max()
    # the denominator holds the appended rows: scores of one query
    # position do not sum to one over the source
    one = RC.attention_scores(q[:, :1], keys[:, : n + 1], n, scaling)
    assert float(one.sum(-1).max()) < 1.0 * group


def test_score_equals_the_readers_own_attention():
    m = _model()
    source = K.full_prefix(m, list(range(3, 43)))
    ids = list(range(50, 62)) + list(range(4, 42))
    before = [(k.clone(), v.clone()) for k, v in source.layers]
    mine = RC.recon_scores(m, source, ids)
    own = RC.reader_attention(m, source, ids)
    assert mine.shape == own.shape == (2, 2, 40)
    assert float((mine - own).abs().max()) < 1e-5
    assert bool(torch.isfinite(mine).all()) and float(mine.min()) > 0
    assert all(
        torch.equal(k, k0) and torch.equal(v, v0)
        for (k, v), (k0, v0) in zip(source.layers, before)
    )
    assert source.rows == 40 and not m.model.layers[0].self_attn._forward_pre_hooks


def test_selection_budget_ties_order_and_nesting():
    scores = torch.tensor(
        [[[0.9, 0.1, 0.5, 0.5, 0.5, 0.2, 0.9, 0.3]], [[0.0, 1, 2, 3, 4, 5, 6, 7]]]
    )
    protected = [0, 7]
    small = RC.scored_index(scores, protected, 4)
    large = RC.scored_index(scores, protected, 6)
    # row 6 leads; rows 2, 3 and 4 tie and the earlier rows win
    assert small.tolist() == [[[0, 2, 6, 7]], [[0, 5, 6, 7]]]
    assert large.tolist() == [[[0, 2, 3, 4, 6, 7]], [[0, 3, 4, 5, 6, 7]]]
    assert bool((small[..., None] == large[..., None, :]).any(-1).all())
    with pytest.raises(AssertionError):
        RC.scored_index(scores, protected, 2)
    with pytest.raises(AssertionError):
        RC.scored_index(scores, protected, 9)
    bad = scores.clone()
    bad[0, 0, 3] = float("nan")
    with pytest.raises(AssertionError):
        RC.scored_index(bad, protected, 4)
    recent = RC.recent_index(8, protected, 5, 2, 3)
    assert recent.shape == (2, 3, 5) and recent[1, 2].tolist() == [0, 4, 5, 6, 7]


def test_head_rows_are_exact_and_match_shared_rows():
    m = _model()
    source = K.full_prefix(m, list(range(3, 43)))
    rows = torch.tensor([0, 5, 9, 20, 38, 39])
    same = rows.expand(2, 2, -1).clone()
    probe = [60, 61, 62]
    a, _ = K.forward(m, K.select(source, rows), probe)
    b, _ = K.forward(m, K.select_heads(source, same), probe)
    assert torch.equal(a, b)
    index = torch.stack(
        [
            torch.stack([rows, torch.tensor([0, 1, 2, 3, 4, 39])]),
            torch.stack([torch.tensor([0, 30, 31, 32, 33, 34]), rows]),
        ]
    )
    prefix = K.select_heads(source, index)
    assert prefix.rows == 6 and prefix.start == 40 and prefix.positions is None
    for li, (k, v) in enumerate(source.layers):
        for h in range(2):
            assert torch.equal(prefix.layers[li][0][0, h], k[0, h, index[li, h]])
            assert torch.equal(prefix.layers[li][1][0, h], v[0, h, index[li, h]])
    c, _ = K.forward(m, prefix, probe)
    assert not torch.equal(a, c)
    with pytest.raises(AssertionError):
        K.select_heads(source, index.flip(-1))
    with pytest.raises(AssertionError):
        K.select_heads(source, index[:, :1])


class _Tok:
    chat_template = "toy"

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[6 + ord(c) % 90 for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + i % 26) for i in ids)


HEAD, TAIL = [1, 2, 3], [4, 5]


def _toy_reader(monkeypatch):
    tok = _Tok()
    ids = lambda text: tok(text).input_ids
    block = lambda record: HEAD + ids(record) + TAIL

    def template_rows(t, record):
        b = block(record)
        protected = [0, 1, 2, len(b) - 2, len(b) - 1]
        spans = [(0, 0)] * 3 + [(i, i + 1) for i in range(len(record))] + [(0, 0)] * 2
        return b, protected, spans, 0

    chat = lambda t, record, q: block(record) + ids(q)
    monkeypatch.setattr(RC, "template_rows", template_rows)
    monkeypatch.setattr(RC, "chat", chat)
    monkeypatch.setattr(D, "chat", chat)
    monkeypatch.setattr(RP, "_question_ids", lambda t, q: ids(q))
    for mod in (RC, RP):
        monkeypatch.setattr(mod, "load_reader", lambda *a: (tok, _model(), {1}))
    pids = iter(range(100, 200))
    monkeypatch.setattr(RC.os, "getpid", lambda: next(pids))
    monkeypatch.setattr(RP.os, "getpid", lambda: next(pids))
    return tok


def _family(name, salt):
    def probes(gold, other):
        return [
            {
                "probe_id": f"{name}:p{j}",
                "question": f"question {j}?",
                "kind": "lookup" if j == 0 else "binding",
                "gold": gold + str(j),
                "distractors": [other + str(j)],
            }
            for j in range(2)
        ]

    return {
        "family_id": name,
        "versions": [
            {"record": f"first {salt} record " * 9, "probes": probes("ab", "ac")},
            {"record": f"other {salt} record " * 9, "probes": probes("ac", "ab")},
        ],
    }


def _export(tmp, monkeypatch, logits="f0"):
    _toy_reader(monkeypatch)
    fams = [_family("f0", "red"), _family("f1", "blue")]
    (tmp / "m.json").write_text(json.dumps({"digest": "d", "splits": {"train": fams}}))
    args = SimpleNamespace(
        manifest=tmp / "m.json",
        model="m",
        revision="r",
        device="cpu",
        split="train",
        families="",
        logits_families=logits,
        arms="",
        out=tmp / "art",
    )
    RC.cmd_export(args)
    return tmp / "art", args


def _consume(art, out):
    RP.cmd_consume(
        SimpleNamespace(model="m", revision="r", device="cpu", artifacts=art, out=out)
    )
    return out


def _verdict(tmp, art, consumers, strict=True):
    RP.cmd_compare(
        SimpleNamespace(
            producer=art,
            consumers=consumers,
            out=tmp / "v.json",
            strict=strict,
            tolerance=0.0,
        )
    )
    return json.loads((tmp / "v.json").read_text())


def test_saved_rows_replay_under_the_strict_validator(tmp_path, monkeypatch):
    art, args = _export(tmp_path, monkeypatch)
    index = json.loads((art / "index.json").read_text())
    assert index["answers"] == 2 * 2 * 2 * 3 and index["pairs"] == 2 * 2 * 3
    assert index["records"] == 4
    for arm, (_, budget) in RC.ARMS.items():
        d = art / arm / "f0_v0"
        meta = json.loads((d / "manifest.json").read_text())
        n = len("first red record " * 9) + 5
        assert meta["rows"] == budget and meta["start"] == meta["source_tokens"] == n
        assert meta["positions"] is None and meta["protected_rows"][:3] == [0, 1, 2]
        assert "record" not in json.dumps(meta["questions"])
        t = load_file(str(d / "payload.safetensors"))
        assert tuple(t["index"].shape) == (2, 2, budget)
        assert tuple(t["key.0"].shape) == (2, budget, 16)
        assert (d / "logits.safetensors").exists()
        assert not (art / arm / "f1_v0" / "logits.safetensors").exists()
    small = load_file(str(art / "scored64" / "f0_v0" / "payload.safetensors"))["index"]
    large = load_file(str(art / "scored128" / "f0_v0" / "payload.safetensors"))["index"]
    assert bool((small[..., None] == large[..., None, :]).any(-1).all())
    recent = load_file(str(art / "template_recent64" / "f0_v0" / "payload.safetensors"))
    n = len("first red record " * 9) + 5
    assert recent["index"][1, 1].tolist() == [0, 1, 2] + list(range(n - 61, n))
    a = _consume(art, tmp_path / "a")
    b = _consume(art, tmp_path / "b")
    v = _verdict(tmp_path, art, [a, b])
    assert v["pass"] and v["strict"], v
    for c in v["consumers"]:
        assert c["answers"] == c["token_identical"] == 24
        assert c["logits_compared"] == c["logits_bit_identical"] == 12
        assert c["log_odds_max_abs_difference"] == 0.0
    rows = [json.loads(l) for l in (a / "answers.jsonl").read_text().splitlines()]
    assert all(r["source_tokens_processed"] == 0 for r in rows)
    assert all(r["continuation_start"] > r["cache_rows"] for r in rows)
    rec = json.loads((a / "consumer.json").read_text())
    assert rec["reader_tokens"] == rec["reader_tokens_in_rows"] > 0
    # the same process twice is not two fresh readers
    assert not _verdict(tmp_path, art, [a, a])["pass"]

    RC.cmd_table(SimpleNamespace(consumer=a, out=tmp_path / "t.json"))
    table = json.loads((tmp_path / "t.json").read_text())
    assert set(table["summary"]) == set(RC.ARMS)
    assert all(s["answers"] == 8 and s["pairs"] == 4 for s in table["summary"].values())
    assert {r["family"] for r in table["rows"]} == {"f0", "f1"}

    args.artifacts, args.out, args.families = art, tmp_path / "i.json", "f0,f1"
    RC.cmd_intervene(args)
    got = json.loads((tmp_path / "i.json").read_text())
    for arm in RC.ARMS:
        s = got["arms"][arm]
        assert s["source_tokens_processed"] == 0 and s["reader_tokens"] > 0
        assert {r["source"] for r in s["rows"]} == set(RC.SOURCES)
        assert s["summary"]["correct"]["answers"] == 8
        live = {(r["artifact"], r["probe"]): r for r in rows}
        for r in s["rows"]:
            if r["source"] == "correct":
                key = (f"{arm}/{r['family']}_v{r['version']}", r["probe"])
                assert r["answer"] == live[key]["answer"]
                assert r["margin"] == live[key]["margin"]
    # a comma list runs only the named arms
    args.arms, args.out = "scored64", tmp_path / "i1.json"
    RC.cmd_intervene(args)
    only = json.loads((tmp_path / "i1.json").read_text())["arms"]
    assert set(only) == {"scored64"} and only["scored64"] == got["arms"]["scored64"]


def _edit_rows(c, fn):
    rows = [json.loads(l) for l in (c / "answers.jsonl").read_text().splitlines()]
    fn(rows)
    (c / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_strict_validator_refuses_missing_fields_and_changed_logits(
    tmp_path, monkeypatch
):
    art, _ = _export(tmp_path, monkeypatch)
    a = _consume(art, tmp_path / "a")
    b = _consume(art, tmp_path / "b")
    assert _verdict(tmp_path, art, [a, b])["pass"]
    for field in ("margin", "correct", "cache_rows", "source_tokens_processed"):
        c = _consume(art, tmp_path / f"no_{field}")
        if field == "source_tokens_processed":
            _edit_rows(
                c, lambda rows: rows[3].__setitem__(field, 0) or rows[3].pop(field)
            )
            with pytest.raises(KeyError):
                _verdict(tmp_path, art, [a, c])
            continue
        _edit_rows(c, lambda rows: rows[3].pop(field))
        v = _verdict(tmp_path, art, [a, c])
        assert not v["pass"] and any("required field" in p for p in v["problems"]), v
    c = _consume(art, tmp_path / "no_logits")
    _edit_rows(c, lambda rows: [r.pop("logits", None) for r in rows])
    v = _verdict(tmp_path, art, [a, c])
    assert not v["pass"] and any("logits missing" in p for p in v["problems"])
    c = _consume(art, tmp_path / "wrong_mark")
    _edit_rows(c, lambda rows: rows[0].__setitem__("correct", not rows[0]["correct"]))
    v = _verdict(tmp_path, art, [a, c])
    assert not v["pass"] and any("mark differs" in p for p in v["problems"])
    c = _consume(art, tmp_path / "wrong_margin")
    _edit_rows(c, lambda rows: rows[0].__setitem__("margin", rows[0]["margin"] + 1e-3))
    v = _verdict(tmp_path, art, [a, c])
    assert not v["pass"] and any("log odds differ" in p for p in v["problems"])
    c = _consume(art, tmp_path / "nan_margin")
    _edit_rows(c, lambda rows: rows[0].__setitem__("margin", float("nan")))
    assert not _verdict(tmp_path, art, [a, c])["pass"]
    c = _consume(art, tmp_path / "no_total")
    rec = json.loads((c / "consumer.json").read_text())
    rec.pop("reader_tokens")
    (c / "consumer.json").write_text(json.dumps(rec))
    assert not _verdict(tmp_path, art, [a, c])["pass"]
    # a producer index without its scores cannot pass
    index = json.loads((art / "index.json").read_text())
    kept = dict(index)
    index.pop("pairs_correct")
    (art / "index.json").write_text(json.dumps(index))
    v = _verdict(tmp_path, art, [a, b])
    assert not v["pass"] and any("index lacks" in p for p in v["problems"])
    (art / "index.json").write_text(json.dumps(kept))
    # changed reference logits: the file is consistent with its
    # manifest, the logits are not the reader's
    d = art / "scored64" / "f0_v1"
    t = load_file(str(d / "logits.safetensors"))
    t["logits.0"][0, 0] += 0.5
    save_file(t, str(d / "logits.safetensors"))
    with pytest.raises(RuntimeError, match="logits digest"):
        _consume(art, tmp_path / "bad")
    meta = json.loads((d / "manifest.json").read_text())
    meta["logits_sha256"] = RP._digest(d / "logits.safetensors")
    (d / "manifest.json").write_text(json.dumps(meta))
    c = _consume(art, tmp_path / "bad")
    assert _verdict(tmp_path, art, [a, c], strict=False)["pass"]
    v = _verdict(tmp_path, art, [a, c])
    assert not v["pass"] and any("logits differ" in p for p in v["problems"]), v


def test_no_reference_logits_at_all_fails_strict(tmp_path, monkeypatch):
    art, _ = _export(tmp_path, monkeypatch, logits="")
    a = _consume(art, tmp_path / "a")
    b = _consume(art, tmp_path / "b")
    assert _verdict(tmp_path, art, [a, b], strict=False)["pass"]
    v = _verdict(tmp_path, art, [a, b])
    assert not v["pass"] and any("no reference logits" in p for p in v["problems"])


def test_a_consumer_cannot_read_a_source(tmp_path, monkeypatch):
    art, _ = _export(tmp_path, monkeypatch)
    good = _consume(art, tmp_path / "good")
    consume = RP.consume_artifact

    def prefills(model, tok, eos, ident, name, d, device):
        K.full_prefix(model, list(range(3, 43)))
        return consume(model, tok, eos, ident, name, d, device)

    monkeypatch.setattr(RP, "consume_artifact", prefills)
    with pytest.raises(RuntimeError, match="may not build a source cache"):
        _consume(art, tmp_path / "bad")
    assert K.full_prefix is not RP._no_source

    # a source read that goes around the helper is counted
    greedy = K.greedy

    def reads(model, prefix, ids, max_new, eos):
        model(input_ids=torch.tensor([list(range(3, 43))]))
        return greedy(model, prefix, ids, max_new, eos)

    monkeypatch.setattr(RP, "consume_artifact", consume)
    monkeypatch.setattr(K, "greedy", reads)
    bad = _consume(art, tmp_path / "bad")
    monkeypatch.setattr(K, "greedy", greedy)
    rows = [json.loads(l) for l in (bad / "answers.jsonl").read_text().splitlines()]
    assert all(r["source_tokens_processed"] == 40 for r in rows)
    v = _verdict(tmp_path, art, [good, bad])
    assert not v["pass"] and any("processed source tokens" in p for p in v["problems"])


REAL = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")


def test_template_rows_of_the_real_chat_template():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            REAL[0], revision=REAL[1], local_files_only=True
        )
    except Exception:
        pytest.skip("reader tokenizer not cached")
    record = "Staff directory of Copperline Studios.\nWren Pemberton lives in Oslo."
    block, protected, spans, lo = RC.template_rows(tok, record)
    assert protected == [0, 1, 2, len(block) - 2, len(block) - 1]
    assert tok.decode(block[:3]) == "<|im_start|>system\n"
    assert tok.decode(block[-2:]) == "<|im_end|>\n"
    kept = [t for i, t in enumerate(block) if i not in set(protected)]
    assert tok.decode(kept) == record
    request, document = RC.recon_ids(tok, record, block, protected)
    assert document == kept and RC.REQUEST in tok.decode(request)
    assert tok.decode(request).endswith("</think>\n\n")
    lines = RC.entry_rows(record, spans, lo)
    assert lines[0][0] == 3 and lines[-1][1] == len(block) - 2
    assert lines[0][1] <= lines[1][0] + 1
    rows = RC.gold_rows(record, spans, lo, "Oslo")
    assert tok.decode([block[i] for i in rows]).strip(" .") == "Oslo"


def test_head_mask_rules_keep_rows_in_chosen_heads():
    torch.manual_seed(3)
    layers, heads, n = 4, 8, 60
    protected = [0, 1, 58, 59]
    scores = torch.rand(layers, heads, n)
    per = scores.mean(1)
    document = torch.ones(n, dtype=torch.bool)
    document[torch.tensor(protected)] = False
    by_layer = RC.band_mask("0-2:20", per, protected)

    def cells(keep):
        return int(keep[:, :, document].sum())

    # no rule: the mask by layer in every head
    plain = RC.head_mask("0-2:20", scores, protected)
    assert torch.equal(plain, by_layer[:, None].expand(-1, heads, -1))
    assert cells(plain) == 2 * heads * 16
    for rule in RC.HEAD_RULES:
        keep = RC.head_mask(f"0-2:20@{rule}2", scores, protected)
        # template rows stay in every head and layer
        assert bool(keep[:, :, ~document].all())
        # layers outside the part keep no document row
        assert not bool(keep[2:, :, document].any())
        # every chosen row sits in exactly 2 heads, other rows in none
        count = keep[:2].sum(1)
        assert torch.equal(count[:, document], by_layer[:2, document].long() * 2)
        assert cells(keep) == 2 * 2 * 16
    mean = scores[:, :, document].mean(2)
    top = RC.head_mask("0-2:20@top2", scores, protected)
    low = RC.head_mask("0-2:20@low2", scores, protected)
    for i in range(2):
        used = top[i][:, document].any(1).nonzero()[:, 0].tolist()
        assert sorted(used) == sorted(mean[i].topk(2).indices.tolist())
        used = low[i][:, document].any(1).nonzero()[:, 0].tolist()
        assert sorted(used) == sorted((-mean[i]).topk(2).indices.tolist())
    # own: the heads that score the row highest
    own = RC.head_mask("0-2:20@own2", scores, protected)
    for row in by_layer[0].nonzero()[:, 0].tolist():
        if document[row]:
            want = scores[0, :, row].topk(2).indices.tolist()
            assert sorted(own[0, :, row].nonzero()[:, 0].tolist()) == sorted(want)
    # deal: every head holds the same number of rows
    deal = RC.head_mask("0-2:20@deal2", scores, protected)
    assert deal[0][:, document].sum(1).tolist() == [4] * heads
    # the draw repeats, and the parts of a condition add
    again = RC.head_mask("0-2:20@rnd2", scores, protected)
    assert torch.equal(again, RC.head_mask("0-2:20@rnd2", scores, protected))
    both = RC.head_mask("0-2:20@top2+2-4:30", scores, protected)
    assert torch.equal(both[:2], top[:2])
    assert torch.equal(
        both[2:], RC.band_mask("2-4:30", per, protected)[2:, None].expand(-1, heads, -1)
    )


def test_cell_rules_keep_the_storage_of_own():
    torch.manual_seed(5)
    layers, heads, n = 4, 8, 60
    protected = [0, 1, 58, 59]
    scores = torch.rand(layers, heads, n)
    document = torch.ones(n, dtype=torch.bool)
    document[torch.tensor(protected)] = False
    doc = scores[:2][:, :, document]
    own = RC.head_mask("0-2:20@own2", scores, protected)
    budget = int(own[:, :, document].sum())
    assert budget == 2 * 2 * 16
    for rule in RC.CELL_RULES:
        count = 4 if rule == "spot" else 2
        keep = RC.head_mask(f"0-2:20@{rule}{count}", scores, protected)
        # template rows stay in every head and layer
        assert bool(keep[:, :, ~document].all())
        # layers outside the part keep no document row
        assert not bool(keep[2:, :, document].any())
        # the storage of 16 document rows in 2 heads of 2 layers
        assert int(keep[:, :, document].sum()) == budget, rule
    each = RC.head_mask("0-2:20@each2", scores, protected)[:2][:, :, document]
    assert each.sum(2).tolist() == [[4] * heads] * 2
    for i in range(2):
        for h in range(heads):
            want = doc[i, h].topk(4).indices.tolist()
            assert sorted(each[i, h].nonzero()[:, 0].tolist()) == sorted(want)
    cell = RC.head_mask("0-2:20@cell2", scores, protected)[:2][:, :, document]
    assert cell.sum((1, 2)).tolist() == [32, 32]
    for i in range(2):
        # every kept cell scores above every cell that is not kept
        assert float(doc[i][cell[i]].min()) > float(doc[i][~cell[i]].max())
    grid = RC.head_mask("0-2:20@grid2", scores, protected)[:2][:, :, document]
    assert float(doc[grid].min()) > float(doc[~grid].max())
    # no head holds more than 16 cells, so with this score cap is grid
    cap = RC.head_mask("0-2:20@cap2", scores, protected)[:2][:, :, document]
    assert int(grid.sum(2).max()) <= 16 and torch.equal(cap, grid)
    spot = RC.head_mask("0-2:20@spot4", scores, protected)[:2][:, :, document]
    rows = doc.mean((0, 1)).topk(16).indices
    held = spot.sum((0, 1))
    assert sorted(held.nonzero()[:, 0].tolist()) == sorted(rows.tolist())
    assert held[rows].tolist() == [4] * 16
    for row in rows.tolist():
        want = doc[:, :, row].reshape(-1).topk(4).values.min()
        assert float(doc[:, :, row][spot[:, :, row]].min()) == float(want)
    peak = RC.head_mask("0-2:20@peak2", scores, protected)[:2][:, :, document]
    for i in range(2):
        rank = doc[i].topk(2, dim=0).values.mean(0)
        rows = rank.topk(16).indices
        held = peak[i].sum(0)
        assert sorted(held.nonzero()[:, 0].tolist()) == sorted(rows.tolist())
        for row in rows.tolist():
            want = doc[i, :, row].topk(2).indices.tolist()
            assert sorted(peak[i, :, row].nonzero()[:, 0].tolist()) == sorted(want)
    # a part with no row count keeps the storage of every row
    whole = RC.head_mask("0-2@cell2", scores, protected)
    assert int(whole[:, :, document].sum()) == 2 * 2 * 56
    # parts add, and a cell rule joins a head rule
    both = RC.head_mask("0-2:20@cell2+2-4:20@own2", scores, protected)
    assert torch.equal(both[:2][:, :, document], cell)
    assert torch.equal(both[2:], RC.head_mask("2-4:20@own2", scores, protected)[2:])
    assert RC.head_spec("0-2:20@spot32", 4) == [(0, 2, 20, "spot", 32)]


def test_cap_limits_each_head_and_keeps_the_greedy_cells():
    torch.manual_seed(7)
    layers, heads, n = 4, 8, 60
    protected = [0, 1, 58, 59]
    scores = torch.rand(layers, heads, n)
    scores[:, 0] *= 50.0
    document = torch.ones(n, dtype=torch.bool)
    document[torch.tensor(protected)] = False
    doc = scores[:2][:, :, document]
    grid = RC.head_mask("0-2:20@grid2", scores, protected)[:2][:, :, document]
    cap = RC.head_mask("0-2:20@cap2", scores, protected)[:2][:, :, document]
    # the grid rule gives head 0 more than 16 cells; cap does not
    assert int(grid.sum(2).max()) > 16
    assert int(cap.sum(2).max()) == 16
    assert int(cap.sum()) == int(grid.sum()) == 2 * 2 * 16
    # the cells of a greedy choice under the same limit
    want = torch.zeros_like(cap)
    held = torch.zeros(2, heads, dtype=torch.long)
    for k in doc.reshape(-1).argsort(descending=True).tolist():
        i, h, r = k // (heads * 56), (k // 56) % heads, k % 56
        if held[i, h] < 16:
            want[i, h, r] = True
            held[i, h] += 1
        if int(held.sum()) == 64:
            break
    assert torch.equal(cap, want)
    assert RC.head_spec("0-16:8192@cap2", 28) == [(0, 16, 8192, "cap", 2)]


def test_score_forms_give_each_head_the_same_weight():
    torch.manual_seed(5)
    scores = torch.rand(4, 8, 40)
    scores[:, 0] *= 50.0
    protected = [0, 1, 39]
    document = torch.ones(40, dtype=torch.bool)
    document[torch.tensor(protected)] = False
    share = RC.head_form(scores, protected, "share")
    rank = RC.head_form(scores, protected, "rank")
    for new in (share, rank):
        assert new.shape == scores.shape
        assert torch.equal(new[:, :, protected], scores[:, :, protected])
        order = scores[:, :, document].argsort(dim=2)
        assert torch.equal(new[:, :, document].argsort(dim=2), order)
    mean = share[:, :, document].mean(2)
    assert torch.allclose(mean, torch.ones_like(mean), atol=1e-5)
    place = rank[:, :, document].sort(dim=2).values
    assert torch.allclose(place[0, 0], torch.linspace(0, 1, 37), atol=1e-6)
    assert torch.equal(place, place[:1, :1].expand_as(place))

    raw = RC.cond_mask("0-4:12", scores, protected)
    assert torch.equal(raw, RC.band_mask("0-4:12", scores.mean(1), protected))
    for mark, new in (("~", share), ("^", rank)):
        rows = RC.cond_mask(mark + "0-4:12", scores, protected)
        assert torch.equal(rows, RC.band_mask("0-4:12", new.mean(1), protected))
        assert rows.sum(1).tolist() == [12] * 4
        cells = RC.cond_mask(mark + "0-2:20@own2", scores, protected)
        assert torch.equal(cells, RC.head_mask("0-2:20@own2", new, protected))
        assert cells.sum() == RC.head_mask("0-2:20@own2", scores, protected).sum()
    # one head with a large score ranks the rows alone in the raw form
    alone = RC.band_mask("0-4:12", scores[:, :1].mean(1), protected)
    assert (raw & alone).sum() > (
        RC.cond_mask("^0-4:12", scores, protected) & alone
    ).sum()
