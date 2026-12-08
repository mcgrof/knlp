// Enhance the quality comparison from the exact values in its HTML table.
// The table and default plot remain readable without JavaScript.
(() => {
  "use strict";

  const select = document.getElementById("quality-model");
  const caption = document.getElementById("quality-caption");
  const table = document.getElementById("quality-data");
  if (!select || !caption || !table) return;

  // A failed enhancement must not leave a selector changing a stale plot.
  select.disabled = true;

  const methods = ["k16v8", "prebias", "k16v2", "kivi"];
  const minimum = -0.01;
  const maximum = 0.52;
  const records = new Map();
  const plot = new Map();
  const modelRows = table.querySelectorAll("tr[data-model]");
  const plotRows = document.querySelectorAll(".quality-row[data-method]");

  function numericText(text) {
    const normalized = text?.trim().replace("−", "-");
    return normalized ? Number(normalized) : NaN;
  }

  function position(value) {
    return ((value - minimum) / (maximum - minimum)) * 100;
  }

  function signedValue(value) {
    const rounded = Number(value.toFixed(5));
    return `${rounded < 0 ? "−" : "+"}${Math.abs(rounded).toFixed(5)}`;
  }

  for (const row of modelRows) {
    const model = row.dataset.model;
    const label = row.dataset.label?.trim();
    if (!model || !label || records.has(model)) return;

    const values = new Map();
    for (const cell of row.querySelectorAll("td[data-method]")) {
      const method = cell.dataset.method;
      const value = numericText(cell.textContent);
      const low = numericText(cell.dataset.low);
      const high = numericText(cell.dataset.high);
      if (
        !methods.includes(method) ||
        values.has(method) ||
        ![value, low, high].every(Number.isFinite) ||
        low < minimum ||
        high > maximum ||
        low > value ||
        high < value
      ) {
        return;
      }
      values.set(method, { value, low, high });
    }
    if (values.size !== methods.length) return;
    records.set(model, { label, values });
  }

  for (const row of plotRows) {
    const method = row.dataset.method;
    const marker = row.querySelector(".quality-marker");
    const value = row.querySelector(".quality-value");
    const interval = row.querySelector(".quality-interval");
    const ci = row.querySelector(".quality-ci");
    if (
      !methods.includes(method) ||
      plot.has(method) ||
      !marker ||
      !value ||
      !interval ||
      !ci
    )
      return;
    plot.set(method, { marker, value, interval, ci });
  }
  if (plot.size !== methods.length) return;

  const options = Array.from(select.options);
  const optionModels = new Set(options.map((option) => option.value));
  if (
    optionModels.size !== options.length ||
    optionModels.size !== records.size ||
    options.some((option) => !records.has(option.value)) ||
    !records.has(select.value)
  ) {
    return;
  }

  function render() {
    const record = records.get(select.value);
    if (!record) return;

    for (const method of methods) {
      const amount = record.values.get(method);
      const elements = plot.get(method);
      elements.marker.style.left = `${position(amount.value)}%`;
      elements.marker.setAttribute("aria-hidden", "true");
      elements.interval.style.left = `${position(amount.low)}%`;
      elements.interval.style.width = `${position(amount.high) - position(amount.low)}%`;
      elements.interval.setAttribute("aria-hidden", "true");
      elements.value.textContent = signedValue(amount.value);
      elements.ci.textContent = `95% CI ${signedValue(amount.low)} to ${signedValue(amount.high)}`;
    }
    caption.textContent = `${record.label} · 8,192 tokens · 24 WikiText-103 documents · 95% intervals across documents`;
  }

  render();
  select.disabled = false;
  select.addEventListener("change", render);
})();
