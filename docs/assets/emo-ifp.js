/* Shared interactions; all charts and measurements also render without JS. */
(() => {
  const destinations = {
  "idea": "emo-ifp-pools.html#idea",
  "setup": "emo-ifp-reproduce.html#setup",
  "pools": "emo-ifp-pools.html#pools",
  "selector": "emo-ifp-pools.html#selector",
  "prefetch": "emo-ifp-storage.html#prefetch",
  "two-drives": "emo-ifp-storage.html#two-drives",
  "third-drive": "emo-ifp-storage.html#third-drive",
  "look-title": "emo-ifp-storage.html#look-title",
  "look-desc": "emo-ifp-storage.html#look-desc",
  "two-drives-arrivals": "emo-ifp-arrivals.html#two-drives-arrivals",
  "arrival-seeds": "emo-ifp-arrivals.html#arrival-seeds",
  "host-memory": "emo-ifp-arrivals.html#host-memory",
  "arrivals": "emo-ifp-arrivals.html#arrivals",
  "arr-title": "emo-ifp-arrivals.html#arr-title",
  "arr-desc": "emo-ifp-arrivals.html#arr-desc",
  "two-resident": "emo-ifp-arrivals.html#two-resident",
  "two-resident-seeds": "emo-ifp-arrivals.html#two-resident-seeds",
  "batching": "emo-ifp-batching.html#batching",
  "batching-long-runs": "emo-ifp-batching.html#batching-long-runs",
  "batching-fewer-pools": "emo-ifp-batching.html#batching-fewer-pools",
  "batching-length-match": "emo-ifp-batching.html#batching-length-match",
  "per-prompt": "emo-ifp-per-prompt.html#per-prompt",
  "per-prompt-load": "emo-ifp-per-prompt.html#per-prompt-load",
  "per-prompt-reselect": "emo-ifp-per-prompt.html#per-prompt-reselect",
  "mixed-batches": "emo-ifp-mixed-batches.html#mixed-batches",
  "mixed-batches-problem": "emo-ifp-mixed-batches.html#mixed-batches-problem",
  "mixed-batches-store": "emo-ifp-mixed-batches.html#mixed-batches-store",
  "mixed-batches-rules": "emo-ifp-mixed-batches.html#mixed-batches-rules",
  "mixed-batches-results": "emo-ifp-mixed-batches.html#mixed-batches-results",
  "mixed-batches-answers": "emo-ifp-mixed-batches.html#mixed-batches-answers",
  "mixed-batches-generation": "emo-ifp-mixed-batches.html#mixed-batches-generation",
  "mixed-batches-one-domain": "emo-ifp-mixed-batches.html#mixed-batches-one-domain",
  "mixed-batches-limits": "emo-ifp-mixed-batches.html#mixed-batches-limits",
  "value": "emo-ifp-pools.html#value",
  "limits": "emo-ifp-reproduce.html#limits",
  "reproduce": "emo-ifp-reproduce.html#reproduce",
  "fresh-clone": "emo-ifp-reproduce.html#fresh-clone",
  "sources": "emo-ifp-reproduce.html#sources"
};
  const revealHash = () => {
    let id; try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    if (!id) return;
    if (document.body.dataset.emoPage === 'overview' && Object.hasOwn(destinations, id)) {
      location.replace(destinations[id]); return;
    }
    const target = document.getElementById(id);
    if (!target) return;
    let parent = target.parentElement;
    while (parent) { if (parent.tagName === 'DETAILS') parent.open = true; parent = parent.parentElement; }
    requestAnimationFrame(() => target.scrollIntoView({block:'start'}));
  };
  revealHash();
  window.addEventListener('hashchange', revealHash);
  document.querySelectorAll('.figure').forEach(figure => {
    const tip = figure.querySelector('.tip');
    if (!tip) return;
    function hide() { tip.style.display = 'none'; }
    function show(event) {
      const mark = event.target.closest('[data-tip]');
      if (!mark) return;
      tip.textContent = mark.dataset.tip; tip.style.display = 'block';
      const outer = figure.getBoundingClientRect(), box = mark.getBoundingClientRect();
      tip.style.left = Math.max(4,Math.min(box.left-outer.left+box.width/2-tip.offsetWidth/2,outer.width-tip.offsetWidth-4))+'px';
      tip.style.top = Math.max(4,box.top-outer.top-tip.offsetHeight-10)+'px';
    }
    figure.addEventListener('pointerover', show);
    figure.addEventListener('focusin', show);
    figure.addEventListener('pointerout', hide);
    figure.addEventListener('focusout', hide);
    figure.addEventListener('keydown', event => { if(event.key==='Escape') hide(); });
  });
})();
