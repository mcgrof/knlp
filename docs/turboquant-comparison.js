// Exact scores live in the visible HTML tables. The chart is an enhancement.
(() => {
  "use strict";

  const modelSelect = document.getElementById("quality-model");
  const taskSelect = document.getElementById("quality-task");
  const caption = document.getElementById("quality-caption");
  const chartRows = Array.from(document.querySelectorAll(".quality-row"));
  if (!modelSelect || !taskSelect || !caption || chartRows.length !== 6) return;

  const models = Array.from(modelSelect.options);
  const tasks = Array.from(taskSelect.options);
  const recipes = chartRows.map((row) => row.dataset.recipe);
  if (new Set(recipes).size !== 6 || recipes.some((recipe) => !recipe)) return;

  const elements = chartRows.map((row) => ({
    bar: row.querySelector(".bar-fill"),
    score: row.querySelector(".quality-score"),
    count: row.querySelector(".quality-count"),
  }));
  if (elements.some(({ bar, score, count }) => !bar || !score || !count))
    return;

  const data = new Map();
  for (const model of models) {
    const table = document.getElementById(`quality-${model.value}`);
    if (!table || !table.dataset.label) return;
    const results = new Map();
    for (const task of tasks) {
      const denominator = Number(task.dataset.denominator);
      if (
        !Number.isInteger(denominator) ||
        denominator < 0 ||
        !task.dataset.score ||
        !task.dataset.description
      )
        return;
      const scores = [];
      for (const recipe of recipes) {
        const cells = table.querySelectorAll(
          `tr[data-recipe="${recipe}"] td[data-task="${task.value}"]`,
        );
        if (cells.length !== 1 || !cells[0].textContent.trim()) return;
        const count = Number(cells[0].textContent.trim());
        const percent = denominator ? (count / denominator) * 100 : count;
        if (
          !Number.isFinite(count) ||
          percent < 0 ||
          percent > 100 ||
          (denominator && !Number.isInteger(count))
        )
          return;
        scores.push({ count, percent });
      }
      results.set(task.value, { denominator, scores });
    }
    data.set(model.value, { label: table.dataset.label, results });
  }

  function update() {
    const model = data.get(modelSelect.value);
    const result = model?.results.get(taskSelect.value);
    const task = tasks.find((option) => option.value === taskSelect.value);
    if (!model || !result || !task) return;
    result.scores.forEach(({ count, percent }, index) => {
      const { bar, score, count: countLabel } = elements[index];
      bar.style.width = `${percent}%`;
      score.textContent = `${percent.toFixed(2)}%`;
      countLabel.textContent = result.denominator
        ? `${count.toLocaleString("en-US")} / ${result.denominator.toLocaleString("en-US")} correct`
        : "mean token F1";
    });
    const taskName = task.textContent.split(" · ")[0];
    const sample = result.denominator
      ? `${result.denominator.toLocaleString("en-US")} questions`
      : "200 questions · grouped by document";
    const explanation = result.denominator
      ? ""
      : " · Word overlap with the reference answer; higher is better.";
    caption.textContent = `${model.label} · ${taskName} · ${task.dataset.score} · ${sample}${explanation}`;
  }

  modelSelect.addEventListener("change", update);
  taskSelect.addEventListener("change", update);
  update();
  modelSelect.disabled = false;
  taskSelect.disabled = false;
})();

// Serving charts read the exact tables, preserving both process blocks.
(() => {
  const budget = document.getElementById('serving-budget');
  const workload = document.getElementById('serving-workload');
  const pass = document.getElementById('serving-pass-bars');
  const latency = document.getElementById('serving-latency-bars');
  if (!budget || !workload || !pass || !latency) return;
  function element(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function bar(label, value, max, result, color) {
    const row = element('div', `bar-row ${color}`);
    row.append(element('span', 'bar-name', label));
    const track = element('div', 'bar-track');
    track.setAttribute('aria-hidden', 'true');
    const fill = element('span', 'bar-fill');
    fill.style.width = `${100 * value / max}%`;
    track.append(fill);
    row.append(track, element('strong', 'bar-number', result));
    return row;
  }
  function update() {
    const table = document.getElementById(`serving-repaired-${budget.value}-${workload.value}`);
    if (!table) return;
    const rows = Array.from(table.tBodies[0].rows, row => Array.from(row.cells, cell => cell.textContent.trim()));
    pass.replaceChildren();
    latency.replaceChildren();
    document.getElementById('serving-chart-caption').textContent = table.caption.textContent.replace(/\s+/g, ' ').trim();
    for (const row of rows) {
      const group = element('div', 'paired-recipe');
      group.append(element('h3', '', row[0]));
      row[2].split(';').forEach((count, i) => {
        const [n, d] = count.trim().split('/').map(Number);
        group.append(bar(`Block ${i + 1}`, n / d * 100, 100, `${(n / d * 100).toFixed(1)}% (${count.trim()})`, i ? 'purple' : 'blue'));
      });
      pass.append(group);
    }
    for (const [column, name, unit, target] of [[4, 'Time to first token', 's', 15], [5, 'Time per output token', 'ms', 50]]) {
      const maxima = rows.map(row => Math.max(...row[column].split('–').map(Number)));
      const scale = Math.ceil(Math.max(target, ...maxima) / 10) * 10;
      latency.append(element('h3', 'latency-heading', `${name} · scale 0–${scale} ${unit}`));
      latency.append(element('p', 'chart-note', `Per-request target: ${target} ${unit}. These bars show p95, not the fraction passing.`));
      rows.forEach((row, i) => latency.append(bar(row[0], maxima[i], scale, `${row[column]} ${unit}`, 'blue')));
    }
  }
  budget.addEventListener('change', update);
  workload.addEventListener('change', update);
  update();
  budget.disabled = false;
  workload.disabled = false;
})();
