// Display only the public export. Historical studies use independent, static evidence.
"use strict";

function matchedGroups(data) {
  if (data?.schema !== "knlp.kv-sharing.results.v1" || !Array.isArray(data.rows)) {
    throw new Error("Unknown results format");
  }
  const groups = new Map();
  for (const row of data.rows) {
    const dimensions = [
      row.cohort, row.source, row.target, row.task, row.protocol, row.metric, row.unit,
      row.device,
    ];
    const names = [...dimensions, row.algorithm_id, row.run_id];
    const interval = row.paired_delta_ci95;
    const counts = [row.integrity_prefixes, row.integrity_branches];
    if ((row.integrity_scope != null && typeof row.integrity_scope !== "string")
        || (row.integrity_bank_sha256 != null && !/^[0-9a-f]{64}$/.test(row.integrity_bank_sha256))
        || counts.some(x => x != null && (!Number.isSafeInteger(x) || x < 0))) {
      throw new Error("Invalid integrity evidence");
    }
    if (interval != null && (!Array.isArray(interval) || interval.length !== 2
        || !interval.every(Number.isFinite) || interval[0] > interval[1])) {
      throw new Error("Invalid paired interval");
    }
    if (names.some(x => typeof x !== "string" || !x.trim())
        || !["cuda", "rocm"].includes(row.device)
        || ![row.cohort, row.evidence_sha256].every(x => /^[0-9a-f]{64}$/.test(x))
        || !Number.isSafeInteger(row.n) || row.n <= 0
        || !Number.isFinite(row.candidate) || !Number.isFinite(row.native)
        || (row.unit === "fraction" && [row.native, row.candidate].some(x => x < 0 || x > 1))
        || typeof row.higher_is_better !== "boolean"
        || !["pass", "fail", "unmeasured", "inconclusive"].includes(row.integrity)) {
      throw new Error("Incomplete public measurement");
    }
    // Even with a shared cohort hash, changes in the native score or unit divide groups.
    const key = JSON.stringify([...dimensions, row.higher_is_better, row.n, row.native]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  for (const rows of groups.values()) {
    rows.sort((a, b) => (a.higher_is_better ? b.candidate - a.candidate : a.candidate - b.candidate));
  }
  return [...groups.values()];
}

function node(tag, text, style) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (style) el.className = style;
  return el;
}

// Each task score may repeat the same branch test from one run.
function integrityRuns(groups) {
  const runs = new Map();
  for (const row of groups.flat()) {
    const key = JSON.stringify([row.algorithm_id, row.run_id, row.integrity_scope ?? "",
      row.algorithm_id === "kv_lingo" && row.task.startsWith("coqa_8B_")]);
    const existing = runs.get(key);
    const fields = ["integrity", "integrity_scope", "integrity_prefixes",
      "integrity_branches", "integrity_bank_sha256", "evidence_sha256"];
    if (existing && fields.some(f => existing[f] !== row[f])) {
      throw new Error("Inconsistent integrity evidence for one run");
    }
    runs.set(key, row);
  }
  return [...runs.values()].sort((a, b) => a.algorithm_id.localeCompare(b.algorithm_id));
}

function verdict(row) {
  const style = row.integrity === "pass" ? "good" : row.integrity === "fail" ? "loss" : "caution";
  const label = node("span", row.integrity, style);
  if (row.integrity_scope) label.append(node("small", " · " + row.integrity_scope));
  return label;
}

function evidence(row) {
  const record = node("p", row.algorithm_id + " · run " + row.run_id, "small");
  record.append(node("br"), "Evidence SHA-256 ", node("code", row.evidence_sha256));
  if (row.integrity_bank_sha256) {
    record.append(node("br"), "Prefix bank SHA-256 ", node("code", row.integrity_bank_sha256));
  }
  return record;
}

function renderIntegrity(row) {
  const group = node("article", undefined, "cohort");
  const title = node("h3", row.algorithm_id + " · ");
  title.append(verdict(row));
  const items = [row.source + " → " + row.target, row.protocol, row.device];
  if (row.integrity_prefixes != null) items.push(row.integrity_prefixes + " prefixes");
  if (row.integrity_branches != null) items.push(row.integrity_branches + " branches");
  if (row.algorithm_id === "kv_lingo" && row.integrity === "unmeasured") {
    items.push(row.task.startsWith("coqa_8B_") ? "8B-first order" : "4B-first order");
  }
  const details = node("details");
  details.append(node("summary", "Run and evidence hashes"), evidence(row));
  group.append(title, node("p", items.join(" · "), "small"), details);
  return group;
}

function renderGroup(rows) {
  const group = node("article", undefined, "cohort");
  const first = rows[0];
  const {source, target, metric, unit, task, protocol, n, device, cohort} = first;
  const high = first.higher_is_better;
  const direction = high ? "higher is better" : "lower is better";
  group.append(
    node("h3", source + " → " + target + " · " + task),
    node("p", [protocol, n + " examples", device, metric, unit, direction, "cohort " + cohort.slice(0, 10)].join(" · "), "small"),
  );
  const wrap = node("div", undefined, "scroll");
  const table = node("table");
  const header = table.createTHead().insertRow();
  const fields = ["Rank", "Method", "Native", "Candidate", "Change", "Paired 95% interval", "Integrity"];
  for (const field of fields) {
    const th = node("th", field);
    th.scope = "col";
    if (["Native", "Candidate", "Change", "Paired 95% interval"].includes(field)) th.className = "numeric";
    header.append(th);
  }
  const number = x => Number(x.toPrecision(6)).toString();
  const body = table.createTBody();
  const details = node("details");
  details.append(node("summary", "Cohort and evidence hashes"), node("code", cohort));
  let rank = 0;
  const competition = new Set(rows.map(r => r.algorithm_id)).size > 1;
  rows.forEach((row, i) => {
    const tr = body.insertRow();
    if (i === 0 || row.candidate !== rows[i - 1].candidate) rank = i + 1;
    tr.append(node("td", competition ? rank : "—"));
    const method = node("th", row.algorithm_id);
    method.scope = "row";
    tr.append(method);
    const delta = row.candidate - row.native;
    const check = node("td");
    check.append(verdict(row));
    if (row.integrity_prefixes != null && row.integrity_branches != null) {
      check.append(node("br"), node("small", row.integrity_prefixes + " prefixes · "
        + row.integrity_branches + " branches"));
    }
    tr.append(
      node("td", number(row.native), "numeric"),
      node("td", number(row.candidate), "numeric"),
      node("td", (delta > 0 ? "+" : "") + number(delta), "numeric"),
      node("td", row.paired_delta_ci95?.map(number).join(" to ") ?? "—", "numeric"),
      check,
    );
    details.append(evidence(row));
  });
  wrap.append(table);
  group.append(wrap, details);
  return group;
}

function feedURL(value, origin) {
  if (!value) return null;
  const url = new URL(value, origin);
  if (!value.startsWith("/") || url.origin !== origin || !["https:", "http:"].includes(url.protocol)
      || url.username || url.password) throw new Error("Expected a same-origin feed path");
  return url;
}

async function loadRuns(container) {
  const integrityOnly = container.dataset.runs === "integrity";
  try {
    const summaries = container.parentElement.querySelectorAll("[data-kv-summary]");
    if (summaries.length) container.replaceChildren();
    const path = document.querySelector('meta[name="kv-sharing-feed"]')?.content.trim();
    const url = feedURL(path, location.origin);
    if (!url) return;
    const response = await fetch(url, {mode: "same-origin", credentials: "omit", redirect: "error"});
    if (!response.ok) throw new Error("Unavailable export");
    const groups = matchedGroups(await response.json());
    if (!groups.length) return;
    const runs = integrityRuns(groups);
    const elements = integrityOnly ? runs.map(renderIntegrity) : groups.map(renderGroup);
    for (const summary of summaries) summary.hidden = true;
    container.replaceChildren(...elements);
  } catch {
    container.replaceChildren(node("p",
      "The public run export could not be verified. Earlier studies remain available above.",
      "small loss"));
  }
}

if (typeof document !== "undefined") {
  for (const controls of document.querySelectorAll(".board .controls")) {
    const items = controls.parentElement.querySelectorAll("[data-group]");
    controls.hidden = false;
    controls.addEventListener("click", event => {
      const key = event.target.dataset.filter;
      if (!key) return;
      for (const button of controls.querySelectorAll("button")) {
        button.setAttribute("aria-pressed", button === event.target ? "true" : "false");
      }
      for (const item of items) {
        item.hidden = key !== "all" && !item.dataset.group.split(" ").includes(key);
      }
    });
  }
  for (const container of document.querySelectorAll("[data-runs]")) loadRuns(container);
}
if (typeof module !== "undefined") module.exports = {matchedGroups, integrityRuns, feedURL};
