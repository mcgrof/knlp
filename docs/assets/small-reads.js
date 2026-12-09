'use strict';
// Recorded values from the Kumo audit. This page does not contact an MCP server.
const kumoRuns = {
  stock: {file:763908096, device:258572288, text:'15.03× file amplification; 5.09× NVMe amplification. These are two different ratios.'},
  reuse: {file:522207232, device:258572288, text:'31.64% fewer submitted file bytes; unchanged cold NVMe bytes. A file-interface improvement does not establish a device-I/O benefit.'},
  warm: {file:763908096, device:0, text:'The same file submissions; zero observed NVMe reads in the warm pass. Zero is supported by a device capture, not inferred from missing data.'}
};
document.querySelectorAll('[data-kumo-demo]').forEach(panel => {
  panel.querySelectorAll('[data-kumo]').forEach(button => button.addEventListener('click', () => {
    const run = kumoRuns[button.dataset.kumo];
    panel.querySelectorAll('[data-kumo]').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    Object.entries({intent:50808962, file:run.file, device:run.device}).forEach(([key, value]) => {
      panel.querySelector(`[data-bar="${key}"]`).style.width = `${value / 763908096 * 100}%`;
      panel.querySelector(`[data-value="${key}"]`).textContent = `${(value / 1e6).toFixed(2)} MB`;
    });
    panel.querySelector('[data-kumo-verdict]').textContent = run.text;
  }));
});
document.querySelectorAll('[data-arithmetic]').forEach(panel => {
  const select = panel.querySelector('select');
  const update = () => {
    const intent = Number(select.value);
    panel.querySelector('[data-ratio]').textContent = `${4096 / intent}×`;
    panel.querySelector('[data-call]').textContent = JSON.stringify({intent_bytes:intent, device_bytes:4096}, null, 2);
    panel.querySelector('[data-answer]').textContent = JSON.stringify({intent_bytes:intent, device_bytes:4096, amplification:4096 / intent, evidence_kind:'arithmetic_on_supplied_numbers'}, null, 2);
  };
  select.addEventListener('change', update);
  update();
});
