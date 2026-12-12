# SPDX-License-Identifier: GPL-2.0
"""Probe one or two local vLLM servers. Output parity alone cannot prove a hit."""

import argparse
import hashlib
import http.client
import json
import math
import time
import uuid


def _digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _selector(raw):
    spec = json.loads(raw)
    if (
        not isinstance(spec, dict)
        or set(spec) != {"algorithm", "config"}
        or not isinstance(spec["algorithm"], str)
        or not spec["algorithm"]
        or not isinstance(spec["config"], dict)
        or type(spec["config"].get("budget_k")) is not int
        or spec["config"]["budget_k"] < 1
    ):
        raise ValueError(
            "expected algorithm and config with a positive integer budget_k"
        )
    _digest(spec)
    return spec


def _jobs(args):
    primary = args.port
    secondary = args.alternate_port or primary
    prefix = [16 + i % 48 for i in range(2 * args.chunk_size)]
    for first, second in ("AB", "BA"):
        shared = uuid.uuid4().hex
        cold = uuid.uuid4().hex
        warm_controls = []
        if args.warm_control:
            control = uuid.uuid4().hex
            warm_controls = [
                ("dense_seed", "D", control, primary),
                ("dense_warm", "D", control, secondary),
            ]
        for role, query, namespace, port in (
            *warm_controls,
            ("fresh", second, cold, secondary),
            ("producer", "D", shared, primary),
            ("first", first, shared, primary),
            ("second", second, shared, secondary),
            ("dense_recheck", "D", shared, secondary if args.warm_control else primary),
        ):
            tags = {"lmcache.tag.pia_trial": namespace}
            if query != "D":
                tags["lmcache.token_drop"] = args.selector
            payload = {
                "model": args.model,
                "request_id": "pia-" + uuid.uuid4().hex,
                "prompt": prefix + [ord(query), 99],
                "add_special_tokens": False,
                "cache_salt": namespace,
                "kv_transfer_params": tags,
                "temperature": 0,
                "max_tokens": 2,
                "ignore_eos": True,
                "return_token_ids": True,
                "logprobs": 1,
            }
            record = {
                "order": first + second,
                "role": role,
                "request_id": payload["request_id"],
                "port": port,
                "query": query,
                "namespace": {
                    "dense_seed": "control",
                    "dense_warm": "control",
                    "fresh": "cold",
                }.get(role, "shared"),
                "prefix_tokens": len(prefix),
                "prompt_sha256": _digest(payload["prompt"]),
            }
            yield record, payload


def _complete(port, payload):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        connection.request(
            "POST",
            "/v1/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"endpoint returned HTTP {response.status}")
        result = json.loads(response.read(2**20))
    finally:
        connection.close()
    (choice,) = result["choices"]
    if choice["prompt_token_ids"] != payload["prompt"]:
        raise ValueError("server changed the prompt token sequence")
    ids = choice["token_ids"]
    scores = choice["logprobs"]["token_logprobs"]
    if (
        len(ids) != 2
        or len(scores) != 2
        or any(type(t) is not int or t < 0 for t in ids)
        or any(type(s) not in (float, int) or not math.isfinite(s) for s in scores)
    ):
        raise ValueError("expected two generated tokens with finite log probabilities")
    return {
        "response_id": result["id"],
        "tokens_sha256": _digest(ids),
        "token_logprobs": scores,
    }


def _mp_counts(port):
    """Sum completed operations across labels without retaining their values."""
    from prometheus_client.parser import text_string_to_metric_families

    names = {
        "lmcache_mp_lookups_requests_total",
        "lmcache_mp_num_finished_retrieves_total",
        "lmcache_mp_num_finished_stores_total",
    }
    counts = dict.fromkeys(sorted(names), 0)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", "/metrics")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("MP metrics unavailable")
        raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("MP metrics exceed size limit")
        for family in text_string_to_metric_families(raw.decode()):
            for sample in family.samples:
                if sample.name in names:
                    counts[sample.name] += sample.value
    finally:
        connection.close()
    return counts


def _compare(reference, after):
    same = reference["tokens_sha256"] == after["tokens_sha256"]
    delta = (
        max(
            abs(x - y)
            for x, y in zip(
                reference["token_logprobs"], after["token_logprobs"], strict=True
            )
        )
        if same
        else None
    )
    return {
        "order": after["order"],
        "role": after["role"],
        "tokens_equal": same,
        "max_logprob_delta": delta,
        "match": same and delta == 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--alternate-port", type=int, help="Serve fresh and second here"
    )
    parser.add_argument(
        "--chunk-size", type=int, required=True, help="MP chunk in tokens"
    )
    parser.add_argument(
        "--selector",
        type=_selector,
        default='{"algorithm":"query_aware","config":{"budget_k":8}}',
    )
    parser.add_argument(
        "--settle", type=float, default=0, help="Seconds after producer"
    )
    parser.add_argument(
        "--execute", action="store_true", help="POST to local lab server(s)"
    )
    parser.add_argument(
        "--warm-control",
        action="store_true",
        help="Compare dense hits against a separate dense hit and report fresh-to-warm drift",
    )
    parser.add_argument(
        "--mp-metrics-port",
        type=int,
        help="Record counter changes on a dedicated local MP service",
    )
    args = parser.parse_args(argv)
    if any(
        p is not None and not 1 <= p <= 65535
        for p in (args.port, args.alternate_port, args.mp_metrics_port)
    ):
        parser.error("invalid port")
    if not 1 <= args.chunk_size <= 16384 or not 0 <= args.settle <= 300:
        parser.error("expected chunk size 1..16384, settle time 0..300")
    requests, comparisons = [], []
    observed = {}
    controls = {"second": "fresh", "dense_recheck": "producer"}
    report = {
        "status": "DRY_RUN",
        "algorithm": args.selector["algorithm"],
        "config_sha256": _digest(args.selector["config"]),
        "cache_hit_verified": False,
        "requests": requests,
        "comparisons": comparisons,
    }
    if args.warm_control:
        controls["dense_recheck"] = "dense_warm"
        controls["producer"] = "dense_seed"
        report["fresh_to_warm"] = []
    for record, payload in _jobs(args):
        requests.append(record)
        if not args.execute:
            continue
        try:
            if args.mp_metrics_port:
                before = _mp_counts(args.mp_metrics_port)
            record.update(_complete(record["port"], payload))
            if args.mp_metrics_port:
                after = _mp_counts(args.mp_metrics_port)
                record["mp_delta"] = {
                    name: after[name] - value for name, value in before.items()
                }
                if any(value < 0 for value in record["mp_delta"].values()):
                    raise ValueError("MP counter reset during probe")
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            report.update(status="ERROR", error_type=type(exc).__name__)
            print(json.dumps(report, indent=2))
            return 2
        if record["role"] in ("producer", "dense_seed"):
            time.sleep(args.settle)
        role = record["role"]
        observed[role] = record
        if args.warm_control and role == "dense_warm":
            report["fresh_to_warm"].append(_compare(observed["dense_seed"], record))
        if role in controls:
            comparisons.append(_compare(observed[controls[role]], record))
    if args.execute:
        report["status"] = (
            "OUTPUTS_MATCH" if all(c["match"] for c in comparisons) else "MISMATCH"
        )
    print(json.dumps(report, indent=2))
    return int(report["status"] == "MISMATCH")


if __name__ == "__main__":
    raise SystemExit(main())
