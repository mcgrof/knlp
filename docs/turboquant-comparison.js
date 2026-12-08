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
