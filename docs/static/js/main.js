// Pipeline tabs (keyboard accessible) and BibTeX copy button. No dependencies.
(function () {
  const tabs = Array.from(document.querySelectorAll('.steps [role="tab"]'));
  function select(tab) {
    tabs.forEach(t => {
      const on = t === tab;
      t.setAttribute('aria-selected', on);
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
    });
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => select(tab));
    tab.addEventListener('keydown', e => {
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (d) {
        e.preventDefault();
        const next = tabs[(i + d + tabs.length) % tabs.length];
        select(next);
        next.focus();
      }
    });
  });

  document.querySelectorAll('.copy').forEach(btn => {
    btn.addEventListener('click', async () => {
      const text = document.getElementById(btn.dataset.target).innerText;
      try {
        await navigator.clipboard.writeText(text);
      } catch (_) {
        const ta = document.createElement('textarea');
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        ta.remove();
      }
      btn.textContent = 'Copied ✓';
      setTimeout(() => (btn.textContent = 'Copy'), 1800);
    });
  });
})();

// Hero demo: draw the matched-filter output and intensity index, with a playhead synced to the video.
(function () {
  const video = document.getElementById('demo-video');
  const mfC = document.getElementById('mf-canvas');
  const idxC = document.getElementById('idx-canvas');
  if (!video || !mfC || !idxC) return;

  const btn = document.getElementById('sound-btn');
  if (btn) {
    btn.addEventListener('click', () => { video.muted = false; video.play(); btn.hidden = true; });
    video.addEventListener('volumechange', () => { btn.hidden = !video.muted; });
  }

  let data = null;
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function plot(canvas, xs, ys, opts, now) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const padL = 40, padR = 6, padT = 10, padB = 18;
    const X = t => padL + (t / data.duration) * (w - padL - padR);
    const Y = v => padT + (1 - v / opts.ymax) * (h - padT - padB);
    const ink = css('--muted'), line = css('--line'), accent = css('--accent'), signal = css('--signal');

    g.font = '11px Inter, system-ui, sans-serif'; g.fillStyle = ink; g.strokeStyle = line; g.lineWidth = 1;
    opts.ticks.forEach(v => {
      g.beginPath(); g.moveTo(padL, Y(v) + 0.5); g.lineTo(w - padR, Y(v) + 0.5); g.stroke();
      g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText(opts.fmt(v), padL - 6, Y(v));
    });
    g.textAlign = 'center'; g.textBaseline = 'alphabetic';
    for (let s = 0; s <= data.duration; s += 30) {
      g.textAlign = s === 0 ? 'left' : s >= data.duration ? 'right' : 'center';
      g.fillText(s === 0 ? '0 s' : s >= data.duration ? s + ' s' : String(s), X(s), h - 4);
    }

    if (opts.threshold != null) {
      g.save(); g.setLineDash([4, 4]); g.strokeStyle = signal;
      g.beginPath(); g.moveTo(padL, Y(opts.threshold)); g.lineTo(w - padR, Y(opts.threshold)); g.stroke(); g.restore();
    }
    const draw = (upto, color, alpha) => {
      g.globalAlpha = alpha; g.strokeStyle = color; g.lineWidth = 1.4; g.beginPath();
      let started = false;
      for (let i = 0; i < xs.length && xs[i] <= upto; i++) {
        const x = X(xs[i]), y = Y(Math.min(ys[i], opts.ymax));
        started ? g.lineTo(x, y) : (g.moveTo(x, y), started = true);
      }
      g.stroke(); g.globalAlpha = 1;
    };
    draw(Infinity, ink, 0.35);
    draw(now, accent, 1);
    g.strokeStyle = signal; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(X(now), padT); g.lineTo(X(now), h - padB); g.stroke();
  }

  function valueAt(xs, ys, t) {
    let lo = 0, hi = xs.length - 1;
    if (t <= xs[0]) return null;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; xs[m] <= t ? lo = m : hi = m - 1; }
    return ys[lo];
  }

  function render() {
    if (!data) return;
    const t = Math.min(video.currentTime || 0, data.duration);
    plot(mfC, data.mf_t, data.mf, { ymax: data.mf_ymax, ticks: data.mf_ticks, fmt: v => v.toFixed(2), threshold: data.threshold }, t);
    plot(idxC, data.idx_t, data.idx, { ymax: data.idx_ymax, ticks: data.idx_ticks, fmt: v => String(v) }, t);
    const m = valueAt(data.mf_t, data.mf, t), k = valueAt(data.idx_t, data.idx, t);
    document.getElementById('mf-now').textContent = m == null ? '–' : m.toFixed(3);
    document.getElementById('idx-now').textContent = k == null ? '–' : String(k);
  }

  let raf = 0;
  function loop() { render(); raf = video.paused ? 0 : requestAnimationFrame(loop); }
  video.addEventListener('play', () => { if (!raf) raf = requestAnimationFrame(loop); });
  ['seeked', 'timeupdate', 'loadedmetadata'].forEach(e => video.addEventListener(e, render));
  window.addEventListener('resize', render);
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', render);

  fetch('static/data/demo_index.json').then(r => r.json()).then(d => { data = d; render(); if (!video.paused) loop(); });
})();
