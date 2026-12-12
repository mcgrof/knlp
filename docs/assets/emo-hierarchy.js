// The comparison freezes assignment and changes physical weight residency alone.
(() => {
  const map = document.querySelector('.route-map');
  const toggle = map.querySelector('.switch');
  const buttons = [...toggle.querySelectorAll('button')];
  const show = mode => {
    const split = mode === 'split';
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
    map.querySelectorAll('.worker').forEach(worker => {
      const n = split ? Number(worker.dataset.experts) : 1160;
      worker.querySelector('strong').textContent = (n * 12 * 2 ** 20 / 1e9).toFixed(2) + ' GB';
      worker.querySelector('.weights span').style.width = (n / 1160 * 100) + '%';
      worker.querySelector('.count').textContent = n.toLocaleString('en-US') + ' routed experts';
    });
    map.querySelector('.summary').textContent = split
      ? '19.65 GB across both GPUs · 32.7% fewer routed weight bytes'
      : '29.19 GB across both GPUs · both hold all five pools';
  };
  buttons.forEach(b => b.addEventListener('click', () => show(b.dataset.mode)));
  toggle.hidden = false;
})();
