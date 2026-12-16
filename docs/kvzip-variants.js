(() => {
  "use strict";
  const buttons = document.querySelectorAll("#pairs .switch button");
  for (const button of buttons) {
    button.addEventListener("click", () => {
      for (const choice of buttons) {
        choice.setAttribute("aria-pressed", String(choice === button));
        document.getElementById(choice.getAttribute("aria-controls")).hidden = choice !== button;
      }
    });
  }

  const model = document.getElementById("model");
  const record = document.getElementById("record");
  function update() {
    let count = 0;
    for (const row of document.querySelectorAll("tr[data-scores]")) {
      row.hidden = model.selectedIndex !== 0 && row.cells[0].textContent !== model.value;
      if (row.hidden) continue;
      count++;
      const pct = Number(row.dataset.scores.split(" ")[record.selectedIndex]) * 100;
      row.querySelector(".bar span").textContent = pct.toFixed(1) + "%";
      row.querySelector(".bar i").style.setProperty("--length", pct + "%");
    }
    document.getElementById("count").textContent = count + " configurations · " + record.value;
  }
  model.addEventListener("change", update);
  record.addEventListener("change", update);
  update();
})();
