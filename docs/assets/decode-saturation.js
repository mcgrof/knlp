(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const percent = change => "+" + (100 * change).toFixed(1) + "%";

  // Read the published coefficients from the table so the plot cannot drift.
  const fits = new Map();
  for (const row of document.querySelectorAll("#fits tbody tr")) {
    const [gpu, context, , ceiling, half, gamma] =
      Array.from(row.cells, cell => cell.textContent.trim().replaceAll(",", ""));
    fits.set(gpu + "/" + context, { ceiling: +ceiling, half: +half, gamma: +gamma });
  }

  const graph = byId("graph");
  const gpu = byId("gpu");
  const context = byId("context");

  function drawCurve() {
    const { ceiling, half, gamma } = fits.get(gpu.value + "/" + context.value);
    const rate = b => ceiling / (1 + Math.pow(half / b, gamma));
    const width = graph.clientWidth;
    const height = width < 400 ? 213 : 250;
    const left = 46, right = width - 14, top = 30, bottom = height - 43;
    const step = Math.ceil(rate(64) / 4 / 100) * 100;
    const x = b => left + (right - left) * b / 64;
    const y = s => bottom - (bottom - top) * s / (4 * step);

    // Draw only the fitted range. No scatter points are inferred from the fit.
    const path = Array.from({ length: 125 }, (_, i) => {
      const b = 2 + i / 2;
      return (i === 0 ? "M" : "L") + x(b).toFixed(2) + " " + y(rate(b)).toFixed(2);
    }).join(" ");
    let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">
      <defs><linearGradient id="shade" x1="0" y1="0" x2="0" y2="1">
        <stop stop-color="var(--accent)" stop-opacity=".21"/>
        <stop offset="1" stop-color="var(--accent)" stop-opacity=".01"/>
      </linearGradient></defs>
      <text x="0" y="13">Fitted output tokens/s</text>`;
    for (let i = 0; i <= 4; i++) {
      const s = i * step;
      svg += `<path d="M${left} ${y(s)} H${right}" stroke="#344e41"/>
        <text x="${left - 8}" y="${y(s) + 4}" text-anchor="end">${s.toLocaleString("en-US")}</text>`;
    }
    for (const b of [2, 8, 16, 32, 48, 64]) {
      svg += `<text x="${x(b)}" y="${bottom + 18}" text-anchor="middle">${b}</text>`;
    }
    svg += `<text x="${(left + right) / 2}" y="${height - 2}" text-anchor="middle">Submitted batch size</text>
      <path d="${path} V${bottom} H${x(2)} Z" fill="url(#shade)"/>
      <path d="${path}" fill="none" stroke="var(--accent)" stroke-width="3" stroke-linecap="round"/>`;
    const crossed = half <= 64;
    if (crossed) {
      const cx = x(half), cy = y(ceiling / 2);
      svg += `<path d="M${left} ${cy} H${cx} V${bottom}" stroke="var(--warm)" stroke-dasharray="4 4" fill="none"/>
        <circle cx="${cx}" cy="${cy}" r="5" fill="var(--warm)" stroke="var(--bg)" stroke-width="2"/>
        <text class="half" text-anchor="end" x="${cx - 6}" y="${cy - 12}">½ ceiling</text>`;
    }
    graph.innerHTML = svg + "</svg>";
    const early = rate(16) / rate(8) - 1;
    const late = rate(64) / rate(32) - 1;
    byId("early").textContent = percent(early);
    byId("late").textContent = percent(late);
    byId("example").textContent = gpu.value + " curve at " + context.value / 1024 + "K context";
    byId("first-gain").textContent = Math.round(100 * early) + "%";
    byId("second-gain").textContent = Math.round(100 * late) + "%";
    byId("fit-note").textContent = gpu.value + " · " + context.value / 1024 + "K context. " +
      (crossed ? "The curve reaches half its fitted ceiling at batch " + half + "." :
        "Half the fitted ceiling lies beyond the sweep (batch " + half + "). The ceiling is uncertain.");
  }

  gpu.addEventListener("change", drawCurve);
  context.addEventListener("change", drawCurve);
  drawCurve();
  document.querySelector(".pickers").hidden = false;
  if ("ResizeObserver" in window) new ResizeObserver(drawCurve).observe(graph);

  function calculate() {
    const p = Number(byId("start").value) / 100;
    const f = 4 / 3;
    const multiplier = f / (1 - p + p * f); // Unchanged Hill curve with gamma = 1.
    byId("start-value").value = byId("start").value + "%";
    for (const [id, fraction] of [["before", p], ["after", p * multiplier]]) {
      byId(id).textContent = (100 * fraction).toFixed(1) + "%";
      byId(id + "-bar").style.width = (100 * fraction) + "%";
    }
    byId("gain").textContent = percent(multiplier - 1);
    byId("delay").textContent = percent(f / multiplier - 1);
  }

  byId("start").addEventListener("input", calculate);
  for (const preset of document.querySelectorAll("[data-start]")) {
    preset.addEventListener("click", () => {
      byId("start").value = preset.dataset.start;
      calculate();
    });
  }
  calculate();
  document.querySelector(".controls").hidden = false;
})();
