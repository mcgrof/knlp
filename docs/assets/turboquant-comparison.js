// All data remains readable without JavaScript.
(() => {
  "use strict";
  const select = document.getElementById("model-select");
  const control = document.querySelector(".model-control");
  const panels = Array.from(document.querySelectorAll(".model-panel"));
  if (!select || !control || !panels.length) return;
  function update() {
    panels.forEach(panel => {
      panel.hidden = panel.dataset.model !== select.value;
    });
  }
  select.addEventListener("change", update);
  update();
  control.hidden = false;
})();
