# SPDX-License-Identifier: MIT
"""Fresh-process replay of compact prefixes.

export: build the compact prefix of every requested family version,
save it (safetensors payload plus a manifest with the reader identity,
logical positions, continuation start, source and checkpoint digests)
and answer every probe from the in-memory prefix.

consume: a new process loads only the saved artifacts and the question
text, never the record, and answers every probe of every artifact.

compare: every consumer must answer every exported probe once, with
token-identical replies, from distinct processes other than the
exporter's; empty or partial consumers fail.

An artifact whose manifest carries the expected answers (the directly
fitted prefixes of ``direct.py --save``, the selected rows of
``recon.py export``) is also scored by the consumer: right answers and
right pairs, the exact first row, the log odds between the two
versions' answers, and the saved reference logits against the
consumer's own. Without ``--strict`` logit differences are reported as
measured and only the tokens have to match.

``compare --strict`` is the gate for a scored artifact set: every
field of the schema must be present, and the tokens, right or wrong
marks, pair counts, log odds, reference logits, first rows and token
counts all have to agree before the verdict passes.

A build that loads no question answers nothing, so it has no marks
of its own to compare with. ``attach`` then writes the questions into
the saved manifests without a model, and ``agree`` is the gate: two
fresh readers must give the same tokens, marks and log odds as each
other, from the saved rows alone.

The consumer counts the tokens the reader actually processes. Every
artifact's count must equal the question, reply and scoring tokens, so
a consumer that prefilled a source is seen. The function that builds a
full source cache is also disabled while a consumer runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import kvpath as K
from . import synth as S
from .diag import divergence
from .qualify import chat, system_block
from .train import MAX_NEW, build_arm, load_reader


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _question_ids(tok, question):
    block = system_block(tok, "x")
    return chat(tok, "x", question)[len(block) :]


def _raw(t: torch.Tensor) -> bytes:
    return t.contiguous().cpu().view(torch.uint8).numpy().tobytes()


def sink_digest(layers) -> str:
    """SHA-256 of the first row of every layer's keys and values."""
    h = hashlib.sha256()
    for k, v in layers:
        h.update(_raw(k[0, :, 0]))
        h.update(_raw(v[0, :, 0]))
    return h.hexdigest()


def write_prefix(d: Path, prefix: K.Prefix) -> str:
    """Save the tensors the reader consumes; returns the file digest.

    A prefix whose rows differ by layer and head also stores ``index``,
    the [layers, heads, rows] logical position of every stored row."""
    tensors = {}
    for i, (k, v) in enumerate(prefix.layers):
        tensors[f"key.{i}"] = k[0].contiguous().cpu()
        tensors[f"value.{i}"] = v[0].contiguous().cpu()
    if prefix.index is not None:
        tensors["index"] = prefix.index.to(torch.int32).contiguous().cpu()
    if prefix.band is not None:
        tensors["band"] = prefix.band.to(torch.uint8).contiguous().cpu()
    save_file(tensors, str(d / "payload.safetensors"))
    return _digest(d / "payload.safetensors")


def read_prefix(d: Path, meta: dict, layers: int, device) -> K.Prefix:
    t = load_file(str(d / "payload.safetensors"), device=device)
    pairs = [(t[f"key.{i}"][None], t[f"value.{i}"][None]) for i in range(layers)]
    if meta["positions"] is None:
        index = t["index"].long().cpu()
        prefix = K.Prefix(pairs, None, meta["start"], index)
        heads = pairs[0][0].shape[1]
        if tuple(index.shape) != (layers, heads, meta["rows"]):
            raise RuntimeError(f"{d.name}: row index shape mismatch")
        if int(index.min()) < 0 or int(index.max()) >= meta["start"]:
            raise RuntimeError(f"{d.name}: a stored row lies outside the source")
        if not bool((index[..., 1:] > index[..., :-1]).all()):
            raise RuntimeError(f"{d.name}: stored rows are not in source order")
    else:
        prefix = K.Prefix(pairs, torch.tensor(meta["positions"]), meta["start"])
        if len(meta["positions"]) != prefix.rows:
            raise RuntimeError(f"{d.name}: row count mismatch")
    if prefix.rows != meta["rows"]:
        raise RuntimeError(f"{d.name}: row count mismatch")
    if "band" in t:
        prefix.band = t["band"].bool().cpu()
        if tuple(prefix.band.shape) != (layers, prefix.rows):
            raise RuntimeError(f"{d.name}: band shape mismatch")
    return prefix


class TokenCount:
    """Counts every token the reader processes while it is active."""

    def __init__(self, model):
        self.model, self.tokens = model, 0

    def __enter__(self):
        def hook(module, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            self.tokens += int(ids.numel())

        self._hook = self.model.register_forward_pre_hook(hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self._hook.remove()


def _no_source(*args, **kwargs):
    raise RuntimeError("a consumer may not build a source cache")


def greedy_tokens(ids, reply) -> int:
    """Tokens ``kvpath.greedy`` processes: the question, then every
    reply token it feeds back."""
    return len(ids) + min(len(reply), MAX_NEW - 1)


def artifact_dirs(root: Path):
    """Every directory under ``root`` that holds a manifest, by its
    path relative to ``root``."""
    found = sorted(p.parent for p in root.rglob("manifest.json"))
    return [(str(d.relative_to(root)), d) for d in found]


@torch.no_grad()
def consume_artifact(model, tok, eos, ident, name, d: Path, device):
    """Answer and score every question of one saved artifact from its
    files alone. Returns the rows, the first-row check (None when the
    manifest holds no first-row digest) and the token counts."""
    meta = json.loads((d / "manifest.json").read_text())
    if meta["identity"] != ident:
        raise RuntimeError(f"{name}: reader identity mismatch")
    if _digest(d / "payload.safetensors") != meta["payload_sha256"]:
        raise RuntimeError(f"{name}: payload digest mismatch")
    prefix = read_prefix(d, meta, ident["layers"], device)
    sink = None
    if "sink_sha256" in meta:
        sink = sink_digest(prefix.layers) == meta["sink_sha256"]
    saved = None
    if "logits_sha256" in meta:
        if _digest(d / "logits.safetensors") != meta["logits_sha256"]:
            raise RuntimeError(f"{name}: reference logits digest mismatch")
        saved = load_file(str(d / "logits.safetensors"), device=device)
    rows = []
    for j, q in enumerate(meta["questions"]):
        ids = _question_ids(tok, q["question"])
        with TokenCount(model) as count:
            reply = K.greedy(model, prefix, ids, MAX_NEW, eos)
            expected = greedy_tokens(ids, reply)
            row = {
                "artifact": name,
                "probe": q["probe"],
                "reply_ids": reply,
                "cache_rows": prefix.rows,
                "continuation_start": prefix.start,
            }
            if "kind" in q:
                row["kind"] = q["kind"]
            if "gold" in q:
                row["answer"] = tok.decode(reply, skip_special_tokens=True)
                row["correct"] = S.score(row["answer"], q)
                row["margin"] = log_odds(
                    model, tok, prefix, ids, q["gold"], q["other_gold"]
                )
                div = divergence(tok, q["gold"], q["other_gold"])
                if div is not None:
                    expected += len(ids) + len(div[0])
            if saved is not None:
                ref = saved[f"logits.{j}"]
                mine = reference_logits(model, prefix, ids, q["reference_reply_ids"])
                expected += len(ids) + len(q["reference_reply_ids"])
                row["logits"] = {
                    "positions": int(ref.shape[0]),
                    "bit_identical": bool(torch.equal(ref, mine)),
                    "max_abs_difference": float(
                        (ref.float() - mine.float()).abs().max()
                    ),
                    "argmax_same": bool(torch.equal(ref.argmax(-1), mine.argmax(-1))),
                }
        row["reader_tokens"] = count.tokens
        row["source_tokens_processed"] = count.tokens - expected
        rows.append(row)
    return rows, sink


@torch.no_grad()
def reference_logits(model, prefix, ids, reply):
    """Teacher-forced logits at every reply position and the stop."""
    logits, _ = K.forward(model, prefix, ids + reply)
    return logits[len(ids) - 1 :]


@torch.no_grad()
def log_odds(model, tok, prefix, ids, gold, other_gold):
    """log p(gold) - log p(other gold) at their first different token."""
    div = divergence(tok, gold, other_gold)
    if div is None:
        return None
    common, own, other = div
    logits, _ = K.forward(model, prefix, ids + common)
    logp = torch.log_softmax(logits[-1].float(), -1)
    return float(logp[own] - logp[other])


def identity(model, tok, revision):
    cfg = model.config
    return {
        "model": cfg._name_or_path,
        "revision": revision,
        "layers": cfg.num_hidden_layers,
        "kv_heads": cfg.num_key_value_heads,
        "head_dim": getattr(cfg, "head_dim", None),
        "rope_theta": K.rope_theta(cfg),
        "dtype": "bfloat16",
        "chat_template_sha256": hashlib.sha256(
            (tok.chat_template or "").encode()
        ).hexdigest(),
    }


@torch.no_grad()
def cmd_export(args):
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    state = torch.load(args.checkpoint, map_location="cpu")
    arm = build_arm(state["arm"], model, tok, manifest, args.slots, args.device)
    arm.load_state_dict(state["state"])
    arm.eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ident = identity(model, tok, args.revision)
    keys, answers = [], []
    fams = manifest["splits"][args.split][: args.families]
    for fam in fams:
        for vi, version in enumerate(fam["versions"]):
            name = f"{fam['family_id']}_v{vi}"
            block = system_block(tok, version["record"])
            prefix = arm(K.full_prefix(model, block))
            d = out / name
            d.mkdir(exist_ok=True)
            payload = write_prefix(d, prefix)
            meta = {
                "identity": ident,
                "positions": prefix.positions.tolist(),
                "start": prefix.start,
                "rows": prefix.rows,
                "source_sha256": hashlib.sha256(version["record"].encode()).hexdigest(),
                "source_tokens": len(block),
                "checkpoint_sha256": _digest(Path(args.checkpoint)),
                "arm": state["arm"],
                "update": state.get("update"),
                "payload_sha256": payload,
                "questions": [
                    {"probe": p["probe_id"], "question": p["question"]}
                    for p in version["probes"]
                ],
            }
            (d / "manifest.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
            for q in meta["questions"]:
                reply = K.greedy(
                    model, prefix, _question_ids(tok, q["question"]), MAX_NEW, eos
                )
                keys.append([name, q["probe"]])
                answers.append(
                    {"artifact": name, "probe": q["probe"], "reply_ids": reply}
                )
    index = {"process_id": os.getpid(), "expected": keys, "identity": ident}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "live.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    print(len(keys), "answers from", len(fams) * 2, "artifacts")


@torch.no_grad()
def cmd_consume(args):
    tok, model, eos = load_reader(args.model, args.revision, args.device)
    ident = identity(model, tok, args.revision)
    root = Path(args.artifacts)
    rows, sinks = [], {}
    build, K.full_prefix = K.full_prefix, _no_source
    try:
        with TokenCount(model) as total:
            for name, d in artifact_dirs(root):
                got, sink = consume_artifact(
                    model, tok, eos, ident, name, d, args.device
                )
                rows += got
                if sink is not None:
                    sinks[name] = sink
    finally:
        K.full_prefix = build
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    record = {
        "process_id": os.getpid(),
        "answers": len(rows),
        "reader_tokens": total.tokens,
        "reader_tokens_in_rows": sum(r["reader_tokens"] for r in rows),
    }
    if sinks:
        record["first_row_exact"] = sinks
    (out / "consumer.json").write_text(json.dumps(record, indent=1))
    print(len(rows), "answers")


def _scored(rows, live):
    """Scores of one consumer's rows, next to the producer's own."""
    pairs = {}
    for r in rows:
        family = r["artifact"].rsplit("_v", 1)[0]
        pairs.setdefault((family, r["probe"]), []).append(r["correct"])
    out = {
        "correct": sum(r["correct"] for r in rows),
        "pairs_correct": sum(len(v) == 2 and all(v) for v in pairs.values()),
        "pairs": len(pairs),
    }
    both = [(r, live.get((r["artifact"], r["probe"]), {})) for r in rows]
    out["correct_same_as_producer"] = sum(
        r["correct"] == p.get("correct") for r, p in both
    )
    gaps = [
        abs(r["margin"] - p["margin"])
        for r, p in both
        if r.get("margin") is not None and p.get("margin") is not None
    ]
    if gaps:
        out["log_odds_compared"] = len(gaps)
        out["log_odds_max_abs_difference"] = max(gaps)
    logits = [r["logits"] for r in rows if "logits" in r]
    if logits:
        out["logits_compared"] = len(logits)
        out["logits_bit_identical"] = sum(x["bit_identical"] for x in logits)
        out["logits_argmax_same"] = sum(x["argmax_same"] for x in logits)
        out["logits_max_abs_difference"] = max(x["max_abs_difference"] for x in logits)
    return out


ROW_FIELDS = (
    "artifact",
    "probe",
    "reply_ids",
    "cache_rows",
    "continuation_start",
    "reader_tokens",
    "source_tokens_processed",
    "answer",
    "correct",
    "margin",
)
LOGIT_FIELDS = ("positions", "bit_identical", "max_abs_difference", "argmax_same")
LIVE_FIELDS = ("artifact", "probe", "reply_ids", "correct", "margin", "has_logits")
INDEX_FIELDS = ("process_id", "expected", "identity", "correct", "pairs_correct")


def strict_problems(name, index, live, expected, rec, rows, tolerance=0.0):
    """Everything a scored artifact set must show before a consumer
    counts as a faithful replay. Returns the list of failures."""
    bad = []
    missing = [f for f in INDEX_FIELDS if f not in index]
    if missing:
        return [f"the producer's index lacks {missing}"]
    if any(f not in r for r in live.values() for f in LIVE_FIELDS):
        return ["a producer row lacks a required field"]
    for f in ("process_id", "answers", "reader_tokens", "reader_tokens_in_rows"):
        if f not in rec:
            bad.append(f"{name} lacks {f}")
    if any(f not in r for r in rows for f in ROW_FIELDS):
        return bad + [f"{name}: an answer row lacks a required field"]
    owed = {k for k, p in live.items() if p["has_logits"]}
    if not owed:
        bad.append("the producer saved no reference logits")
    for r in rows:
        if ((r["artifact"], r["probe"]) in owed) != ("logits" in r):
            return bad + [f"{name}: reference logits missing or unexpected"]
    checked = [r["logits"] for r in rows if "logits" in r]
    if any(f not in x for x in checked for f in LOGIT_FIELDS):
        return bad + [f"{name}: a logit record lacks a required field"]
    if rec.get("reader_tokens") != rec.get("reader_tokens_in_rows"):
        bad.append(f"{name} processed tokens outside its answers")
    sinks = rec.get("first_row_exact", {})
    artifacts = {k[0] for k in expected}
    if set(sinks) != artifacts:
        bad.append(f"{name} checked the first row of {len(sinks)} artifacts")
    both = [(r, live.get((r["artifact"], r["probe"]))) for r in rows]
    both = [(r, p) for r, p in both if p is not None]
    if sum(bool(r["correct"]) == bool(p["correct"]) for r, p in both) != len(rows):
        bad.append(f"{name}: a right or wrong mark differs from the producer's")
    scored = _scored(rows, live)
    if scored["correct"] != index["correct"]:
        bad.append(f"{name}: {scored['correct']} right, producer {index['correct']}")
    if scored["pairs_correct"] != index["pairs_correct"]:
        bad.append(
            f"{name}: {scored['pairs_correct']} right pairs, producer "
            f"{index['pairs_correct']}"
        )
    for r, p in both:
        if (r["margin"] is None) != (p["margin"] is None):
            bad.append(f"{name}: log odds present on one side only")
            break
        if r["margin"] is not None and not abs(r["margin"] - p["margin"]) <= tolerance:
            bad.append(f"{name}: log odds differ from the producer's")
            break
    if not all(x["argmax_same"] for x in checked):
        bad.append(f"{name}: a reference logit argmax differs")
    if any(not x["max_abs_difference"] <= tolerance for x in checked):
        bad.append(f"{name}: reference logits differ by more than {tolerance}")
    return bad


def cmd_compare(args):
    root = Path(args.producer)
    index = json.loads((root / "index.json").read_text())
    expected = {tuple(k) for k in index["expected"]}
    live = {
        (r["artifact"], r["probe"]): r
        for r in map(json.loads, (root / "live.jsonl").read_text().splitlines())
    }
    problems, consumers, pids = [], [], []
    if not expected or set(live) != expected:
        problems.append("the producer's expected set is empty or incomplete")
    for c in args.consumers:
        c = Path(c)
        rec = json.loads((c / "consumer.json").read_text())
        pids.append(rec["process_id"])
        rows = [json.loads(l) for l in (c / "answers.jsonl").read_text().splitlines()]
        keys = [(r["artifact"], r["probe"]) for r in rows]
        if not rows:
            problems.append(f"{c.name} answered nothing")
        if len(set(keys)) != len(keys):
            problems.append(f"{c.name} answered a probe twice")
        if set(keys) != expected:
            problems.append(
                f"{c.name} answered {len(set(keys) & expected)} of {len(expected)}"
            )
        same = sum(
            r["reply_ids"] == live.get((r["artifact"], r["probe"]), {}).get("reply_ids")
            for r in rows
        )
        dirty = sum(r["source_tokens_processed"] != 0 for r in rows)
        if dirty:
            problems.append(f"{c.name} processed source tokens")
        if not all(rec.get("first_row_exact", {}).values()):
            problems.append(f"{c.name} loaded a changed first row")
        entry = {"dir": str(c), "answers": len(rows), "token_identical": same}
        if rows and all("correct" in r for r in rows):
            entry.update(_scored(rows, live))
        if args.strict:
            problems += strict_problems(
                c.name, index, live, expected, rec, rows, args.tolerance
            )
        consumers.append(entry)
    if len(set(pids)) != len(pids) or index["process_id"] in pids or len(pids) < 2:
        problems.append("consumers are not two distinct fresh processes")
    ok = not problems and all(c["token_identical"] == len(expected) for c in consumers)
    verdict = {
        "expected": len(expected),
        "strict": bool(args.strict),
        "producer": {
            k: index[k]
            for k in ("answers", "correct", "pairs_correct", "pairs")
            if k in index
        },
        "consumers": consumers,
        "problems": problems,
        "pass": ok,
    }
    Path(args.out).write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))


def cmd_attach(args):
    """Write the questions into the manifests of a build that loaded
    none. Loads no model and leaves every payload as it is."""
    from .recon import _questions  # recon imports this module

    manifest = json.loads(Path(args.manifest).read_text())
    versions = {
        f"{fam['family_id']}_v{vi}": (version, fam["versions"][1 - vi])
        for fam in manifest["splits"][args.split]
        for vi, version in enumerate(fam["versions"])
    }
    root = Path(args.artifacts)
    index = json.loads((root / "index.json").read_text())
    if index.get("expected") or index.get("answers"):
        raise RuntimeError("the build answered questions; nothing to attach")
    keys, metas = [], []
    for name, d in artifact_dirs(root):
        meta = json.loads((d / "manifest.json").read_text())
        version, other = versions[d.name]
        record = hashlib.sha256(version["record"].encode()).hexdigest()
        if meta["source_sha256"] != record:
            raise RuntimeError(f"{name}: not built from this record")
        if meta["questions"]:
            raise RuntimeError(f"{name}: already holds questions")
        if _digest(d / "payload.safetensors") != meta["payload_sha256"]:
            raise RuntimeError(f"{name}: payload digest mismatch")
        meta["questions"] = _questions(version, other)
        keys += [[name, q["probe"]] for q in meta["questions"]]
        metas.append((d / "manifest.json", meta))
    for path, meta in metas:
        path.write_text(json.dumps(meta, indent=1, sort_keys=True))
    attached = {
        "process_id": os.getpid(),
        "builder_process_id": index["process_id"],
        "manifest_digest": manifest["digest"],
        "split": args.split,
        "artifacts": len(metas),
        "expected": keys,
    }
    (root / "attached.json").write_text(json.dumps(attached, indent=1))
    print(len(keys), "questions attached to", len(metas), "artifacts")


def cmd_agree(args):
    """Gate for a build that answered nothing: every fresh reader
    answers every attached question once from the saved rows alone,
    and the readers agree on every token, mark and log odds."""
    root = Path(args.artifacts)
    index = json.loads((root / "index.json").read_text())
    attached = json.loads((root / "attached.json").read_text())
    expected = {tuple(k) for k in attached["expected"]}
    artifacts = {k[0] for k in expected}
    problems, consumers, pids, answers = [], [], [], []
    if index.get("expected") or index.get("answers"):
        problems.append("the build answered questions")
    if not expected:
        problems.append("no questions were attached")
    for c in args.consumers:
        c = Path(c)
        rec = json.loads((c / "consumer.json").read_text())
        rows = [json.loads(l) for l in (c / "answers.jsonl").read_text().splitlines()]
        by = {(r["artifact"], r["probe"]): r for r in rows}
        pids.append(rec.get("process_id"))
        answers.append(by)
        entry = {"dir": str(c), "answers": len(rows)}
        if len(by) != len(rows):
            problems.append(f"{c.name} answered a probe twice")
        if set(by) != expected:
            problems.append(
                f"{c.name} answered {len(set(by) & expected)} of {len(expected)}"
            )
        if any(f not in r for r in rows for f in ROW_FIELDS):
            problems.append(f"{c.name}: an answer row lacks a required field")
        else:
            entry.update(_scored(rows, {}))
            del entry["correct_same_as_producer"]
            if any(r["source_tokens_processed"] != 0 for r in rows):
                problems.append(f"{c.name} processed source tokens")
        if rec.get("reader_tokens") is None or rec.get("reader_tokens") != rec.get(
            "reader_tokens_in_rows"
        ):
            problems.append(f"{c.name} processed tokens outside its answers")
        sinks = rec.get("first_row_exact", {})
        if set(sinks) != artifacts or not all(sinks.values()):
            problems.append(f"{c.name} did not load every exact first row")
        consumers.append(entry)
    if len(set(pids)) != len(pids) or len(pids) < 2:
        problems.append("readers are not two distinct fresh processes")
    if {index["process_id"], attached["process_id"]} & set(pids):
        problems.append("a reader shares a process with the build")
    first, agreement = answers[0], []
    for c, other in zip(args.consumers[1:], answers[1:]):
        both = [(first[k], other[k]) for k in sorted(set(first) & set(other))]
        gaps = [
            abs(a["margin"] - b["margin"])
            for a, b in both
            if a.get("margin") is not None and b.get("margin") is not None
        ]
        entry = {
            "dir": str(c),
            "compared": len(both),
            "token_identical": sum(a["reply_ids"] == b["reply_ids"] for a, b in both),
            "marks_identical": sum(
                bool(a.get("correct")) == bool(b.get("correct")) for a, b in both
            ),
            "log_odds_on_one_side_only": sum(
                (a.get("margin") is None) != (b.get("margin") is None) for a, b in both
            ),
            "log_odds_max_abs_difference": max(gaps) if gaps else None,
        }
        agreement.append(entry)
        if entry["compared"] != len(expected):
            problems.append(f"{Path(c).name}: not every answer has a partner")
        if entry["token_identical"] != entry["compared"]:
            problems.append(f"{Path(c).name}: replies differ between readers")
        if entry["marks_identical"] != entry["compared"]:
            problems.append(f"{Path(c).name}: marks differ between readers")
        if entry["log_odds_on_one_side_only"] or (
            gaps and not max(gaps) <= args.tolerance
        ):
            problems.append(f"{Path(c).name}: log odds differ between readers")
    verdict = {
        "expected": len(expected),
        "build_answers": index.get("answers", 0),
        "consumers": consumers,
        "agreement": agreement,
        "problems": problems,
        "pass": not problems,
    }
    Path(args.out).write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))
    if problems:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="Qwen/Qwen3-1.7B")
    common.add_argument(
        "--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    )
    common.add_argument("--device", default="cuda")
    common.add_argument("--slots", type=int, default=64)
    p = sub.add_parser("export", parents=[common])
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--families", type=int, default=8)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("consume", parents=[common])
    p.add_argument("--artifacts", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_consume)
    p = sub.add_parser("compare")
    p.add_argument("--producer", required=True)
    p.add_argument("--consumers", nargs="+", required=True)
    p.add_argument(
        "--strict",
        action="store_true",
        help="require the full scored schema and gate on every check",
    )
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="largest allowed logit or log-odds difference under --strict",
    )
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("attach")
    p.add_argument("--manifest", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--artifacts", required=True)
    p.set_defaults(func=cmd_attach)
    p = sub.add_parser("agree")
    p.add_argument("--artifacts", required=True)
    p.add_argument("--consumers", nargs="+", required=True)
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="largest allowed log-odds difference between readers",
    )
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_agree)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
