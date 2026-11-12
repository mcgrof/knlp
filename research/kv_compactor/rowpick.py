"""Exact rows of a record chosen in several ways, with no fit.

Every prefix saved here holds unchanged source rows: the template
rows and document rows up to ``--rows``, one set per layer and
key-value head. The ways differ only in which document rows they
keep, so a score of the saved prefixes compares row choices and
nothing else. ``choice score`` reads the saved directories.

  scored        the largest attention a row receives while the reader
                repeats the record; the start rows of the fit
  random        random rows, another set for every layer and head
  token-random  one random set for all layers and heads
  first         the first document rows
  recent        the last document rows
  spread        evenly spaced document rows
  shared        one set for all layers and heads: the largest mean of
                the ``scored`` scores over layers and heads
  layer         one set per layer: the largest mean over its heads
  layer-max     one set per layer: the largest score of any head
  layer-span    ``layer`` with the score averaged over ``--span``
                neighbour rows, so that kept rows come in runs
  surprise      one set: the tokens the reader predicts worst from
                the record before them
  lines         one set: the tokens that end a line, then the
                ``shared`` order
  practice      the largest attention a row receives while the reader
                works the kept practice of the record (``--practice``,
                the files the self-study fit keeps); the off-record
                practice is left out
  written       the same for the five-option practice the reader wrote
                from the record (``--written SUFFIX`` names the files
                ``<record><SUFFIX>.pt`` in the practice directory)
  layer-practice, layer-written
                one set per layer: the ``layer`` score and the
                practice or written score, each as a share of its
                layer's total, added
  asked         the largest attention a row receives while the reader
                reads the record's own multiple-choice questions
  asked-shared  the same scores as one set for all layers and heads

  even, odd     the ``asked`` scores from only the questions at even
                or odd position in the record's list

``practice``, ``written``, ``asked``, ``even`` and ``odd`` also come
as ``-layer`` (one set per layer, the mean over its heads) and
``-shared`` (one set for all layers and heads).

``asked`` and ``asked-shared`` read the evaluation questions, so they
are a bound on what a row choice can reach and not a method. They
are built only when named. ``even`` and ``odd`` split that bound:
score a prefix built from one half on the questions of the other
half to see whether rows chosen for some questions serve the rest.
When an ``asked`` way is built, the
output also tells for every other way the share of the ``asked`` rows
it keeps and the share of their score.

``--dump DIR`` saves for every record the scores behind the choices
as a mean over the heads of each layer, with the record's tokens, so
that a new way to rank rows can be tried from the saved scores. When
a way reads the evaluation questions the dump also holds the scores
of every question on its own (``asked_each``).
``--dump-values 8,14`` adds the value rows of those layers to the
dump, all heads side by side, as inputs for a ranking that reads
the rows themselves.
``--given DIR`` reads such a ranking back: ``DIR/<record>.pt`` holds
a dict of scores, and the way ``given-KEY`` keeps the best rows of
score ``KEY``. A [source rows] score gives one set for all layers
and heads, a [layers, source rows] score one set per layer.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import kvpath as K
from . import recon as C
from . import replay as R
from . import selfstudy as S
from .choice import ask
from .qualify import chat, system_block
from .train import load_reader

WAYS = (
    "scored",
    "random",
    "token-random",
    "first",
    "recent",
    "spread",
    "shared",
    "layer",
    "surprise",
    "lines",
    "practice",
    "asked",
    "asked-shared",
    "layer-max",
    "layer-span",
    "practice-layer",
    "practice-shared",
    "written",
    "written-layer",
    "written-shared",
    "asked-layer",
    "layer-practice",
    "layer-written",
    "even",
    "even-layer",
    "even-shared",
    "odd",
    "odd-layer",
    "odd-shared",
)


SOURCES = ("practice", "written", "asked", "even", "odd")


def shared_index(score, protected, budget: int, layers: int, heads: int):
    """One row set for all layers and heads: the template rows and
    the best rows of a [source rows] score."""
    index = C.scored_index(score[None, None].float(), protected, budget)
    return index.expand(layers, heads, -1).clone()


def layer_index(per, protected, budget: int, heads: int):
    """One row set per layer: the template rows and the best rows of
    a [layers, source rows] score."""
    index = C.scored_index(per[:, None].float(), protected, budget)
    return index.expand(-1, heads, -1).clone()


def layer_share(score, doc):
    """[layers, source rows] mean over heads as a share of the layer's
    total over document rows."""
    per = score.float().mean(1)
    return per / per[:, doc].sum(1, keepdim=True).clamp_min(1e-12)


def spread_index(n: int, protected, budget: int, layers: int, heads: int):
    """The template rows and evenly spaced document rows."""
    keep = set(protected)
    assert len(keep) < budget <= n, (len(keep), budget, n)
    document = [i for i in range(n) if i not in keep]
    count = budget - len(keep)
    picks = {document[int((j + 0.5) * len(document) / count)] for j in range(count)}
    assert len(picks) == count
    rows = torch.tensor(sorted(keep | picks))
    return rows.expand(layers, heads, -1).clone()


@torch.no_grad()
def surprise(model, block, step: int = 1024) -> torch.Tensor:
    """[source rows] negative log-probability of every token given the
    tokens before it. The first token has none and gets zero."""
    logits = K.forward(model, None, block)[0][:-1]
    ids = torch.tensor(block[1:], device=logits.device)
    out = [torch.zeros(1)]
    for a in range(0, len(ids), step):
        logp = F.log_softmax(logits[a : a + step].float(), -1)
        out.append(-logp.gather(1, ids[a : a + step, None])[:, 0].cpu())
    return torch.cat(out)


@torch.no_grad()
def demand(model, source: K.Prefix, prompts, chunk: int = 0) -> torch.Tensor:
    """[layers, kv heads, source rows] largest attention every source
    row receives over several token lists, each appended to the
    source on its own."""
    best = None
    for ids in prompts:
        s = C.recon_scores(model, source, ids, chunk)
        best = s if best is None else torch.maximum(best, s)
    assert best is not None, "nothing to read"
    return best


def kept(index, n: int) -> torch.Tensor:
    """[layers, heads, source rows] bool: the rows of an index."""
    mask = torch.zeros(*index.shape[:2], n, dtype=torch.bool)
    return mask.scatter_(2, index, True)


def practice_prompts(path: Path, record: str, limit: int):
    """Prompt and reply tokens of the kept practice of a record, the
    off-record task left out, at most ``limit`` evenly spaced ones."""
    assert path.exists(), f"{path}: no kept practice"
    blob = torch.load(path, map_location="cpu")
    digest = hashlib.sha256(record.encode()).hexdigest()
    assert blob["key"]["record"] == digest, f"{path}: another record"
    found = [e["prompt"] + e["reply"] for e in blob["examples"] if e["task"] != "off"]
    assert found, f"{path}: no practice on the record"
    if limit and len(found) > limit:
        found = [found[int(j * len(found) / limit)] for j in range(limit)]
    return [[int(t) for t in ids] for ids in found]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="docs")
    ap.add_argument("--families", default="", help="comma list; empty: all")
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--ways", default="scored,random,first,recent,spread,shared")
    ap.add_argument("--score-chunk", type=int, default=0)
    ap.add_argument("--seed", type=int, default=61031)
    ap.add_argument("--practice", default="", help="directory of kept practice")
    ap.add_argument("--practice-limit", type=int, default=128)
    ap.add_argument("--written", default="", help="file suffix, as _choose128")
    ap.add_argument("--span", type=int, default=9)
    ap.add_argument("--asked-shifts", default="0")
    ap.add_argument("--save", required=True)
    ap.add_argument("--dump", default="", help="directory for the row scores")
    ap.add_argument("--dump-values", default="", help="layers, as 8,14")
    ap.add_argument("--given", default="", help="directory of given row scores")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ways = args.ways.split(",")
    given = [w for w in ways if w.startswith("given-")]
    assert set(ways) - set(given) <= set(WAYS), ways
    assert len(set(ways)) == len(ways), ways
    assert not given or args.given, "--given is not given"
    built = [w for w in ways if w not in given]
    uses = {w: {x for x in built if w in x.split("-")} for w in SOURCES}
    assert not uses["practice"] or args.practice, "--practice is not given"
    assert not uses["written"] or (args.practice and args.written), "--written"
    assert args.span % 2 == 1, "--span is odd"
    manifest = json.loads(Path(args.manifest).read_text())
    tok, model, _ = load_reader(args.model, args.revision, args.device)
    ident = R.identity(model, tok, args.revision)
    stub = len(system_block(tok, "x"))
    out = {
        "manifest_digest": manifest["digest"],
        "identity": ident,
        "args": vars(args),
        "records": [],
    }
    for fam in C._families(manifest, args.split, args.families):
        for vi, version in enumerate(fam["versions"]):
            record, name = version["record"], f"{fam['family_id']}_v{vi}"
            t0 = time.perf_counter()
            block, protected, _, _ = C.template_rows(tok, record)
            source = K.full_prefix(model, block)
            n, layers = source.rows, len(source.layers)
            heads = source.layers[0][0].shape[1]
            doc = torch.ones(n, dtype=torch.bool)
            doc[torch.tensor(protected)] = False
            g = torch.Generator().manual_seed(args.seed)
            repeat, mean, index, got = None, None, {}, {}
            if (
                args.dump
                or {"scored", "shared", "lines"} & set(built)
                or any("layer" in w.split("-")[:1] for w in built)
            ):
                request, document = C.recon_ids(tok, record, block, protected)
                repeat = C.recon_scores(
                    model, source, request + document, args.score_chunk
                )
                mean = repeat.mean((0, 1))
            for src, suffix in (("practice", ""), ("written", args.written)):
                if uses[src]:
                    prompts = practice_prompts(
                        Path(args.practice) / f"{name}{suffix}.pt",
                        record,
                        args.practice_limit,
                    )
                    got[src] = demand(model, source, prompts)
            each = []
            if uses["asked"] or uses["even"] or uses["odd"]:
                each = [
                    demand(
                        model,
                        source,
                        [
                            chat(tok, "x", ask(q, int(s))[0])[stub:]
                            for s in args.asked_shifts.split(",")
                        ],
                    )
                    for q in version["choices"]
                ]
            for src, part in (
                ("asked", each),
                ("even", each[::2]),
                ("odd", each[1::2]),
            ):
                if uses[src]:
                    got[src] = torch.stack(part).amax(0)
            asked = got.get("asked")
            if args.dump:
                Path(args.dump).mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "record": name,
                        "tokens": block,
                        "protected": protected,
                        "surprise": surprise(model, block).float(),
                        "repeat": repeat.float().mean(1),
                        **{k: v.float().mean(1) for k, v in got.items()},
                        "asked_each": [e.float().mean(1).half().cpu() for e in each],
                        "values": {
                            int(layer): source.layers[int(layer)][1][0]
                            .transpose(0, 1)
                            .reshape(n, -1)
                            .half()
                            .cpu()
                            for layer in args.dump_values.split(",")
                            if layer
                        },
                    },
                    Path(args.dump) / f"{name}.pt",
                )
            if given:
                scores = torch.load(Path(args.given) / f"{name}.pt")
            for way in ways:
                src, _, form = way.partition("-")
                if way in given:
                    score = scores[form].float()
                    assert score.shape[-1] == n, (way, tuple(score.shape), n)
                    if score.dim() == 1:
                        idx = shared_index(score, protected, args.rows, layers, heads)
                    else:
                        assert score.shape == (layers, n), tuple(score.shape)
                        idx = layer_index(score, protected, args.rows, heads)
                elif way in ("layer-practice", "layer-written"):
                    per = layer_share(repeat, doc) + layer_share(got[form], doc)
                    idx = layer_index(per, protected, args.rows, heads)
                elif src in got and form == "":
                    idx = C.scored_index(got[src], protected, args.rows)
                elif src in got and form == "layer":
                    idx = layer_index(got[src].mean(1), protected, args.rows, heads)
                elif src in got and form == "shared":
                    score = got[src].mean((0, 1))
                    idx = shared_index(score, protected, args.rows, layers, heads)
                elif way == "layer-max":
                    per = repeat.float().amax(1)
                    idx = layer_index(per, protected, args.rows, heads)
                elif way == "layer-span":
                    per = F.avg_pool1d(
                        repeat.float().mean(1)[:, None],
                        args.span,
                        1,
                        args.span // 2,
                        count_include_pad=False,
                    )[:, 0]
                    idx = layer_index(per, protected, args.rows, heads)
                elif way == "scored":
                    idx = C.scored_index(repeat, protected, args.rows)
                elif way == "random":
                    scores = torch.rand(layers, heads, n, generator=g)
                    idx = C.scored_index(scores, protected, args.rows)
                elif way == "token-random":
                    score = torch.rand(n, generator=g)
                    idx = shared_index(score, protected, args.rows, layers, heads)
                elif way == "first":
                    score = -torch.arange(n).float()
                    idx = shared_index(score, protected, args.rows, layers, heads)
                elif way == "recent":
                    idx = C.recent_index(n, protected, args.rows, layers, heads)
                elif way == "spread":
                    idx = spread_index(n, protected, args.rows, layers, heads)
                elif way == "shared":
                    idx = shared_index(mean, protected, args.rows, layers, heads)
                elif way == "layer":
                    idx = layer_index(repeat.mean(1), protected, args.rows, heads)
                elif way == "surprise":
                    score = surprise(model, block)
                    idx = shared_index(score, protected, args.rows, layers, heads)
                elif way == "lines":
                    ends = torch.tensor(["\n" in tok.decode([t]) for t in block])
                    score = mean + 2.0 * ends.float()
                    idx = shared_index(score, protected, args.rows, layers, heads)
                else:
                    raise AssertionError(way)
                index[way] = idx
            share = (args.rows - len(protected)) * layers * heads
            told = {}
            if asked is not None:
                best = index.get("asked")
                if best is None:
                    best = C.scored_index(asked, protected, args.rows)
                top = float(asked[kept(best, n) & doc].sum())
            for way, idx in index.items():
                mask = kept(idx, n) & doc
                told[way] = {"tokens_kept": int(mask.any(0).any(0).sum())}
                for ref in ("scored", "asked"):
                    if ref in index and ref != way:
                        both = mask & kept(index[ref], n)
                        told[way][f"{ref}_rows"] = round(int(both.sum()) / share, 4)
                if asked is not None and way != "asked":
                    told[way]["asked_score"] = round(float(asked[mask].sum()) / top, 4)
                S.save(
                    Path(args.save) / way / name,
                    model,
                    tok,
                    ident,
                    way,
                    K.select_heads(source, idx),
                    record,
                    block,
                    [],
                    [],
                    {"rows_chosen": way, "seed": args.seed, "updates": 0},
                    False,
                    kind="exact source rows",
                )
            out["records"].append(
                {
                    "record": name,
                    "tokens": n,
                    "template_rows": len(protected),
                    "ways": told,
                }
            )
            Path(args.out).write_text(json.dumps(out, indent=1))
            print(
                name,
                "tokens",
                n,
                " ".join(
                    f"{w} {t['tokens_kept']}"
                    + (f"/{t['asked_score']:.2f}" if "asked_score" in t else "")
                    for w, t in told.items()
                ),
                f"{time.perf_counter() - t0:.0f}s",
                flush=True,
            )
            del source
            if model.device.type == "cuda":
                torch.cuda.empty_cache()
    print("ROWPICK END", len(out["records"]), "records")


if __name__ == "__main__":
    main()
