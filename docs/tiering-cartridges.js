(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const fmt = value => value.toLocaleString("en-US", { maximumFractionDigits: 2 });
  const write = (id, text) => { byId(id).textContent = text; };
  const number = id => byId(id).validity.valid ? byId(id).valueAsNumber : NaN;
  const example = [
    200, 160, 130, 100, 60, ...Array(5).fill(40), ...Array(5).fill(10),
    ...Array(10).fill(5), ...Array(50).fill(1), ...Array(25).fill(0),
  ];
  let counts = example;
  let target = 90;
  const buttons = document.querySelectorAll("[data-percent]");

  function plot() {
    const n = counts.length;
    let sum = 0;
    const sums = counts.map(value => (sum += value));
    const at = pct => sums.findIndex(x => x * 100 >= pct * sum) + 1;
    const k = at(target);
    const covered = sums[k - 1];
    const hot = Math.ceil(n * 0.05);
    const pct = value => fmt(100 * value / sum) + "%";
    const extra = at(95) - at(90);
    write("scenario", (counts === example ? "Illustrative month" : "Your counts") +
      " · " + fmt(n) + " documents · " + fmt(sum) + " eligible reads");
    write("coverage-result", fmt(k) + " of " + fmt(n) + (n === 1 ? " document" : " documents"));
    const detail = (k === 1 ? "It covers " : "They cover ") + fmt(covered) +
      " of " + fmt(sum) + " reads (" + pct(covered) + ").";
    write("covered", detail);
    write("curve-desc", byId("coverage-result").textContent + ". " + detail);
    write("extra", extra ? "Moving from 90% to 95% adds " + fmt(extra) +
      (extra === 1 ? " document" : " documents") + " for " +
      fmt(sums[at(95) - 1] - sums[at(90) - 1]) + " more reads." :
      "The same documents cover both targets.");
    write("hottest", (hot === 1 ? "The busiest document covers " :
      "The busiest " + fmt(hot) + " documents cover ") + pct(sums[hot - 1]) +
      " of reads (top 5%, rounded up).");
    for (const btn of buttons) {
      btn.setAttribute("aria-pressed", String(Number(btn.dataset.percent) === target));
    }

    const x = rank => (54 + 392 * rank / n).toFixed(2);
    const y = rank => (224 - 204 * sums[rank - 1] / sum).toFixed(2);
    let path = "M54 224";
    // Draw a vertex at each change of slope and at the coverage threshold.
    for (let j = 1; j <= n; j++) {
      if (j !== k && counts[j - 1] === counts[j]) continue;
      path += "L" + x(j) + " " + y(j);
      if (j === k) byId("fill").setAttribute("d", path + "V224Z");
    }
    byId("line").setAttribute("d", path);
    byId("guide").setAttribute("d", "M54 " + y(k) + "H" + x(k) + "V224");
    byId("marker").setAttribute("cx", x(k));
    byId("marker").setAttribute("cy", y(k));
    write("middle", n > 1 ? fmt(Math.floor(n / 2)) : "");
    byId("middle").setAttribute("x", x(Math.floor(n / 2)));
    write("end", fmt(n));
  }

  for (const btn of buttons) {
    btn.addEventListener("click", () => {
      target = Number(btn.dataset.percent);
      plot();
    });
  }
  byId("apply").addEventListener("click", () => {
    const raw = byId("counts").value.trim();
    const values = raw.split(/[\s,]+/);
    if (!/^\d+(?:[\s,]+\d+)*$/.test(raw) || values.length > 10000 ||
        values.some(value => Number(value) > 1e9) || !values.some(value => Number(value) > 0)) {
      write("error", "Enter up to 10,000 whole counts from 0 to 1 billion. At least one must be positive.");
      return;
    }
    counts = values.map(Number).sort((a, b) => b - a);
    write("error", "");
    plot();
  });
  function reset() {
    counts = example;
    target = 90;
    byId("counts").value = counts.join(", ");
    write("error", "");
    plot();
  }
  byId("reset").addEventListener("click", reset);

  function capacity() {
    const mb = number("budget");
    if (!Number.isFinite(mb)) {
      write("capacity", "Enter a nonnegative budget in MB.");
      write("capacity-detail", "");
      return;
    }
    const decoded = Math.floor(mb / 809.5);
    const whole = Math.floor(mb / 2010);
    write("capacity", fmt(decoded) + (decoded === 1 ? " decoded store" : " decoded stores"));
    write("capacity-detail", "The same space fits " + fmt(whole) +
      (whole === 1 ? " whole-record cache." : " whole-record caches.") +
      " These are upper bounds for equal-size documents before allocator overhead.");
  }

  function payback() {
    const cost = number("hours") * 3600000;
    const saving = number("saving");
    const reads = number("future");
    if (![cost, saving, reads].every(Number.isFinite)) {
      write("payback", "Check the three inputs.");
      write("judgment", "Use a nonnegative build cost and a whole number of reads.");
      return;
    }
    if (saving <= 0) {
      write("payback", "No GPU time saved");
      write("judgment", "More reads cannot repay the build cost at this rate.");
      return;
    }
    const required = Math.ceil(cost / saving);
    if (!Number.isSafeInteger(required)) {
      write("payback", "Beyond the calculator’s range");
      write("judgment", "The saving is too small to recover this cost in the selected period.");
      return;
    }
    write("payback", fmt(required) + (required === 1 ? " read" : " reads") + " to break even");
    const seconds = saving * reads / 1000;
    const units = seconds >= 3600 ? fmt(seconds / 3600) + " GPU-hours" :
      seconds > 0 && seconds < 1 ? fmt(seconds * 1000) + " GPU-ms" : fmt(seconds) + " GPU-seconds";
    write("judgment", fmt(reads) + (reads === 1 ? " read saves " : " reads save ") +
      units + " before build cost. " + (reads < required ? "Keep the store." :
        "The GPU savings cover the build. Check quality, latency and storage costs."));
  }
  byId("budget").addEventListener("input", capacity);
  for (const field of ["hours", "saving", "future"]) {
    byId(field).addEventListener("input", payback);
  }
  reset();
  capacity();
  payback();
})();
