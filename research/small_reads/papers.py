# SPDX-License-Identifier: MIT
"""Import a retained, labeled paper queue without fetching URLs or starting jobs."""

import hashlib
import re
import time
import xml.etree.ElementTree as ET

from .common import atomic_json, encoded, finite_number, loads, locked, read_json

NS = "{https://podcast.do-not-panic.com/ns/research/1}"
KV = "kv cache sharing"
SMALL = "small random reads"
ROUTES = (KV, SMALL)
MAX_BYTES = 32 * 1024 * 1024
ARXIV = re.compile(r"([0-9]{4}\.[0-9]{4,5})(v[1-9][0-9]{0,5})?\Z")
VERSION = re.compile(r"[A-Za-z0-9_.-]{1,96}\Z")


def _rss(text):
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("Unsupported XML declaration")
    try:
        rss = ET.fromstring(text)
    except ET.ParseError as error:
        raise ValueError("Invalid queue XML") from error
    channel = rss.find("channel")
    if rss.tag != "rss" or channel is None:
        raise ValueError("Expected RSS channel")
    rows = []
    for item in channel.findall("item"):
        data = item.findtext(NS + "research")
        if data is None:
            rows.append(None)
            continue
        row = loads(data)
        if not isinstance(row, dict) or row.get("arxiv_id") != item.findtext("guid"):
            raise ValueError("Research metadata disagrees with RSS guid")
        rows.append(row)
    rows.extend(loads(node.text or "") for node in channel.findall(NS + "candidate"))
    return rows, loads(channel.findtext(NS + "metrics", "{}"))


def _json(text):
    data = loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected a paper queue object")
    if data.get("schema_version") == 1 and isinstance(data.get("candidates"), list):
        return data["candidates"], data.get("metrics", {})
    sections = {"bridge", "public", "memory", "monitor", "deferred", "out_of_scope"}
    if (
        not data
        or data.keys() - sections
        or not all(isinstance(v, list) for v in data.values())
    ):
        raise ValueError("Expected research snapshot or sectioned queue")
    return [row for group in data.values() for row in group], {}


def _metrics(values):
    if not isinstance(values, dict):
        raise ValueError("Invalid classifier metrics")
    result = {}
    for name in (
        "classified",
        "papers",
        "matched",
        "omitted_candidates",
        "omitted_abstracts",
    ):
        if name in values:
            result[name] = _count(values[name])
    for name in ("cpu_ms", "elapsed_ms"):
        if name in values:
            result[name] = finite_number(values[name], name)
    if "counts" in values:
        if not isinstance(values["counts"], dict):
            raise ValueError("Invalid label counts")
        result["counts"] = {
            k: _count(values["counts"][k]) for k in ROUTES if k in values["counts"]
        }
    return result


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid classifier count")
    return value


def _lead(row, research, labels):
    base, pinned = row.get("arxiv_id"), row.get("arxiv_id_versioned")
    if not isinstance(base, str) or (
        pinned is not None and not isinstance(pinned, str)
    ):
        raise ValueError("Invalid arXiv identity")
    identity = ARXIV.fullmatch(pinned or base)
    if not identity or identity[1] != base:
        raise ValueError("Inconsistent arXiv identity")
    revision = identity[2]
    if row.get("url") and not re.fullmatch(
        r"https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/"
        + re.escape(base)
        + (f"(?:{revision})?" if revision else "")
        + r"(?:\.pdf)?/?",
        row["url"],
    ):
        raise ValueError("Source URL disagrees with arXiv identity")
    title, abstract = row.get("title"), row.get("abstract", "")
    if (
        not isinstance(title, str)
        or not title.strip()
        or len(title) > 2048
        or not isinstance(abstract, str)
    ):
        raise ValueError("Invalid paper metadata")
    evidence = research.get("evidence")
    reasons = {}
    for label in labels:
        why = evidence.get(label) if isinstance(evidence, dict) else None
        if (
            not isinstance(why, list)
            or not 1 <= len(why) <= 12
            or not all(
                isinstance(reason, str) and reason.strip() and len(reason) <= 512
                for reason in why
            )
        ):
            raise ValueError("Missing or invalid classifier evidence")
        reasons[label] = why
    lead = {
        "arxiv_id": base,
        "revision": revision,
        "title": title,
        "source_url": "https://arxiv.org/abs/" + base,
        "classifier_version": research["version"],
        "labels": labels,
        "evidence": reasons,
    }
    return lead, abstract


def parse(snapshot):
    rows, metrics = (
        _rss(snapshot) if snapshot.lstrip().startswith("<") else _json(snapshot)
    )
    if len(rows) > 20000:
        raise ValueError("Oversized paper queue")
    leads, unclassified, versions = {}, 0, set()
    for row in rows:
        if row is None:
            unclassified += 1
            continue
        if not isinstance(row, dict) or row.get("visibility", "public") != "public":
            raise ValueError("Expected public paper fields")
        research = row.get("research", row)
        if not isinstance(research, dict):
            raise ValueError("Invalid research annotation")
        if "version" not in research:
            unclassified += 1
            continue
        version, labels = research["version"], research.get("labels")
        if (
            not isinstance(version, str)
            or not VERSION.fullmatch(version)
            or not isinstance(labels, list)
            or not all(isinstance(v, str) for v in labels)
        ):
            raise ValueError("Invalid classifier version or labels")
        versions.add(version)
        selected = [name for name in ROUTES if name in labels]
        if not selected:
            continue
        lead = _lead(row, research, selected)
        key = (lead[0]["arxiv_id"], lead[0]["revision"])
        if key in leads and leads[key] != lead:
            raise ValueError("Conflicting observations of one paper revision")
        leads[key] = lead
    return list(leads.values()), {
        "labels_present": bool(versions),
        "classifier_versions": sorted(versions),
        "producer_metrics": _metrics(metrics),
        "records_received": len(rows),
        "unclassified": unclassified,
    }


def ingest(service, snapshot, expected_sha256):
    """Commit a snapshot receipt once. An interrupted batch can be redelivered."""
    if not isinstance(snapshot, str) or len(snapshot) > MAX_BYTES:
        raise ValueError("Expected bounded UTF-8 snapshot")
    raw = snapshot.encode("utf-8")
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Queue size or SHA-256 mismatch")
    store = service.store
    index = store.root / "routed" / (expected_sha256 + ".json")
    with locked(store.root / "routing.lock"):
        if index.exists():
            rid = read_json(index)["routing_id"]
            receipt = store.get(rid)
            if (
                not rid.startswith("routing-")
                or receipt["snapshot_sha256"] != expected_sha256
            ):
                raise ValueError("Wrong snapshot index")
            return {"routing_id": rid, **receipt}
        start, cpu = time.monotonic_ns(), time.process_time_ns()
        leads, meta = parse(snapshot)
        routes = {key: [] for key in ROUTES}
        pending, batch = [], []
        for lead, abstract in leads:
            if not lead["revision"]:
                pending.append(lead)
                continue
            if KV in lead["labels"]:
                routes[KV].append(lead)
            if SMALL in lead["labels"]:
                routes[SMALL].append(dict(lead))
                why = " ".join(lead["evidence"][SMALL])
                batch.append(
                    {
                        "queue": "papers",
                        "event_kind": "paper",
                        "source_url": lead["source_url"],
                        "revision": lead["revision"],
                        "title": lead["title"],
                        "summary": (why + "\n" + abstract).strip()[:8192],
                        "evidence": [
                            {
                                "uri": "urn:sha256:" + expected_sha256,
                                "sha256": expected_sha256,
                            }
                        ],
                    }
                )
        if len(encoded([routes, pending])) > 12 * 1024 * 1024:
            raise ValueError("Split the queue into smaller snapshots")
        if batch:
            with locked(store.root / "candidates.lock"):
                existing = {
                    item["source_key"]: (key, item)
                    for key, item in store.list("candidate")
                }
                for lead, event in zip(routes[SMALL], batch):
                    lead.update(service._enqueue_candidate(event, existing))
                    if lead["duplicate"]:
                        prior = store.get(lead["candidate_id"])["candidate"]
                        lead["content_changed"] = any(
                            prior[k] != event[k] for k in ("summary", "title")
                        )
        receipt = {
            "schema_version": 1,
            "snapshot_sha256": expected_sha256,
            **meta,
            "routes": routes,
            "needs_revision": pending,
            "counts": {name: len(items) for name, items in routes.items()},
            "ingest_metrics": {
                "new_candidates": sum(not r["duplicate"] for r in routes[SMALL]),
                "duplicate_candidates": sum(r["duplicate"] for r in routes[SMALL]),
                "elapsed_ms": (time.monotonic_ns() - start) / 1e6,
                "cpu_ms": (time.process_time_ns() - cpu) / 1e6,
            },
            "jobs_started": 0,
        }
        rid = store.put("routing", receipt)
        atomic_json(index, {"routing_id": rid})
        return {"routing_id": rid, **receipt}


def _routing(service, routing_id):
    if not routing_id.startswith("routing-"):
        raise ValueError("Expected a routing receipt")
    return service.store.get(routing_id)


def advance(
    service,
    routing_id,
    candidate_id,
    policy_id,
    assessment_profile,
    implementation_profile,
):
    """One admitted step. Redelivery does not change the policy or pay twice."""
    from .common import digest, identifier

    receipt = _routing(service, routing_id)
    if not any(r["candidate_id"] == candidate_id for r in receipt["routes"][SMALL]):
        raise ValueError("Candidate is outside this small-reads receipt")
    # Snapshot timestamps and unrelated paper changes must not trigger jobs.
    policy = [candidate_id, identifier(policy_id), identifier(assessment_profile)]
    key = "assessment-" + digest(policy)
    assessment = service.start_candidate_assessment(
        candidate_id, assessment_profile, key
    )
    assessment = service.get_evidence(assessment["job_id"])
    result = {
        "candidate_id": candidate_id,
        "assessment_job_id": assessment["job_id"],
        "stage": "assessment",
        "state": assessment["state"],
    }
    if assessment["state"] != "COMPLETED":
        return result
    result["verdict"] = assessment["result"]["assessment"]["verdict"]
    if result["verdict"] != "candidate" or not implementation_profile:
        return result
    key = "implementation-" + digest(
        [*policy, assessment["result_id"], implementation_profile]
    )
    job = service.start_workflow_implementation(
        candidate_id, assessment["job_id"], implementation_profile, key
    )
    job = service.get_evidence(job["job_id"])
    result.update(
        stage="implementation", implementation_job_id=job["job_id"], state=job["state"]
    )
    if job["state"] == "COMPLETED":
        result.update(
            proposal_id=job["result_id"], qualification=job["result"]["status"]
        )
    return result


def _measurement(capture):
    from .analysis import analyze

    analysis = analyze(capture)
    return {
        "adapter": capture["provenance"]["adapter"],
        **{
            key: analysis[key]
            for key in (
                "evidence_kind",
                "device_evidence",
                "counts",
                "features",
                "ratios",
                "timing",
            )
        },
    }


def report(service, routing_id):
    """Group attempts by paper, including failed work. Never sum across snapshots."""
    from collections import Counter

    receipt = _routing(service, routing_id)
    by_id = {
        r["candidate_id"]: {
            "arxiv_id": r["arxiv_id"],
            "revision": r["revision"],
            "candidate_id": r["candidate_id"],
            "jobs": [],
        }
        for r in receipt["routes"][SMALL]
    }
    stages, states, verdicts = Counter(), Counter(), Counter()
    for path in sorted(service.jobs.root.glob("job-*/job.json")):
        stub = read_json(path)
        if stub.get("candidate_id") not in by_id:
            continue
        job = service.get_evidence(path.parent.name)
        row = {
            name: job.get(name)
            for name in (
                "job_id",
                "kind",
                "profile_id",
                "workflow_id",
                "state",
                "created_at",
                "result_id",
                "metrics",
            )
        }
        stages[job["kind"]] += 1
        states[job["state"]] += 1
        if job["state"] == "COMPLETED":
            if job["kind"] == "assessment":
                row["verdict"] = job["result"]["assessment"]["verdict"]
                verdicts[row["verdict"]] += 1
            elif job["kind"] == "implementation":
                row["qualification"] = job["result"]["status"]
                row["workflow_id"] = job["result"]["proposal"]["workflow"]["id"]
            elif job["kind"] == "experiment":
                row["measurement"] = _measurement(job["result"])
        by_id[job["candidate_id"]]["jobs"].append(row)
    for paper in by_id.values():
        paper["jobs"].sort(key=lambda j: j["created_at"])
    return {
        "routing_id": routing_id,
        **{
            name: receipt[name]
            for name in (
                "snapshot_sha256",
                "classifier_versions",
                "producer_metrics",
                "counts",
                "ingest_metrics",
                "unclassified",
            )
        },
        "needs_revision": len(receipt["needs_revision"]),
        "attempts_by_stage": dict(stages),
        "states": dict(states),
        "verdicts": dict(verdicts),
        "papers": list(by_id.values()),
    }
