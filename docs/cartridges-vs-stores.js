(() => {
  "use strict";
  const model = document.getElementById("reader");
  const budget = document.getElementById("store-budget");
  const source = document.getElementById("comparison-records");
  if (!model || !budget || !source) return;
  let records;
  try {
    records = JSON.parse(source.textContent);
  } catch {
    return;
  }
  if (
    !Array.isArray(records) ||
    records.length !== 7 ||
    records.some(
      (r) =>
        !["8B", "14B"].includes(r.model) ||
        ![38.5, 50, 77, 100].includes(r.budget) ||
        ![r.store, r.cart, r.whole].every(
          (v) => Number.isFinite(v) && v >= 0 && v <= 1,
        ) ||
        ![r.storeMB, r.cartMB, r.wholeMB, r.diff, r.low, r.high, r.p].every(
          Number.isFinite,
        ) ||
        r.low > r.diff ||
        r.high < r.diff ||
        !["above", "no decision"].includes(r.verdict),
    )
  )
    return;
  const percent = (x) => `${(100 * x).toFixed(1)}%`;
  const points = (x) => `${x < 0 ? "−" : "+"}${Math.abs(x * 100).toFixed(1)}`;
  const size = (x) =>
    x.toLocaleString("en-US", {
      minimumFractionDigits: x < 1000 ? 1 : 0,
      maximumFractionDigits: x < 1000 ? 1 : 0,
    });
  function render() {
    const available = records.filter((r) => r.model === model.value);
    for (const option of budget.options)
      option.disabled = !available.some(
        (r) => r.budget === Number(option.value),
      );
    if (!available.some((r) => r.budget === Number(budget.value)))
      budget.value = String(Math.max(...available.map((r) => r.budget)));
    const r = available.find((r) => r.budget === Number(budget.value));
    if (!r) return;
    document.getElementById("comparison-caption").textContent =
      `Qwen3-${r.model} · ${r.budget}% store budget · cartridge training seed 42`;
    const labels = [
      [
        "store-result",
        r.store,
        `KVzip+ · K8/V4 · ${size(r.storeMB)} MB target`,
      ],
      ["cartridge-result", r.cart, `${r.cartFormat} · ${size(r.cartMB)} MB`],
      ["whole-result", r.whole, `K16/V16 · ${size(r.wholeMB)} MB · reference`],
    ];
    for (const [id, accuracy, label] of labels) {
      const row = document.getElementById(id);
      row.querySelector(".answer-track > span").style.width =
        `${accuracy * 100}%`;
      row.querySelector(".answer-value").textContent = percent(accuracy);
      row.querySelector(".answer-detail").textContent = label;
    }
    const wins = r.verdict === "above";
    document
      .getElementById("result-reading")
      .classList.toggle("inconclusive", !wins);
    document.getElementById("result-status").textContent = wins
      ? "Store ahead in this test"
      : "No clear winner in this comparison";
    const relation =
      r.budget === 100 || r.budget === 38.5
        ? "at about the same size"
        : `with a ${r.budget}% store budget`;
    document.getElementById("result-heading").textContent =
      `${points(r.diff)} percentage points ${relation}.`;
    document.getElementById("result-explanation").textContent =
      `The store uses a ${size(r.storeMB)} MB target; the cartridge is ${size(r.cartMB)} MB. The 95% interval for the accuracy gain is ${points(r.low)} to ${points(r.high)} points.${wins ? "" : " The reported decision rule does not establish a winner."}`;
    document.getElementById("result-stat").textContent =
      `Sign-test p = ${r.p.toFixed(4)} · no multiple-comparison correction`;
  }
  render();
  model.disabled = false;
  budget.disabled = false;
  model.addEventListener("change", render);
  budget.addEventListener("change", render);
  function revealAnchor() {
    const target = document.getElementById(location.hash.slice(1));
    for (let element = target; element; element = element.parentElement)
      if (element.tagName === "DETAILS") element.open = true;
  }
  addEventListener("hashchange", revealAnchor);
  revealAnchor();
})();
