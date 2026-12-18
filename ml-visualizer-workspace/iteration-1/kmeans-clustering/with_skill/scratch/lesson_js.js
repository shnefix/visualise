const { palette, onTheme, canvas, range, Stepper, loop, tip, quiz, tex, rng } = MLViz;

/* ---------------------------------------------------------------------
   1. Simulation model (single source of truth)
   A run is precomputed as a list of snapshots so Back / jump-to-step are exact:
     H[0]            { phase:'init',   C: starting centroids, A: null }
     then for t = 1, 2, ...:
     { phase:'assign', it:t, C, A: nearest-centroid labels, changed, J }
     { phase:'update', it:t, C: means of each cluster, A, moved, J }
   and the run ends with an assign step where changed === 0 (converged).
   Data live in a 10 × 10 world, y pointing up.
   --------------------------------------------------------------------- */
const clampW = v => Math.min(9.8, Math.max(0.2, v));
const blob = (r, cx, cy, s, n) => Array.from({ length: n }, () => [clampW(cx + s * r.normal()), clampW(cy + s * r.normal())]);
const DATASETS = {
  blobs4: () => { const r = rng(11); return [...blob(r, 2.6, 7.4, 0.75, 40), ...blob(r, 7.4, 7.8, 0.85, 40), ...blob(r, 2.8, 2.6, 0.9, 40), ...blob(r, 7.3, 2.9, 0.7, 40)]; },
  uneven: () => { const r = rng(23); return [...blob(r, 3.4, 5.0, 1.25, 110), ...blob(r, 7.9, 7.6, 0.45, 25), ...blob(r, 7.9, 2.6, 0.45, 25)]; },
  uniform: () => { const r = rng(5); return Array.from({ length: 150 }, () => [0.5 + 9 * r(), 0.5 + 9 * r()]); },
  moons: () => { const r = rng(9); return Array.from({ length: 160 }, (_, i) => { const y = i % 2, t = r() * Math.PI;
      const p = y ? [1 - Math.cos(t), 0.5 - Math.sin(t)] : [Math.cos(t), Math.sin(t)];
      return [clampW(5 + 2.9 * (p[0] - 0.5) + 0.25 * r.normal()), clampW(5.2 + 2.9 * (p[1] - 0.25) + 0.25 * r.normal())]; }); },
};
const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
function initCentroids(P, k, method, seed) {
  const r = rng(seed * 7919 + k);
  if (method === 'random') {             // "Forgy": k distinct data points chosen uniformly at random
    const idx = P.map((_, i) => i);
    for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (idx.length - i)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    return idx.slice(0, k).map(i => P[i].slice());
  }
  // k-means++: first centre uniform; each next one is a data point drawn with probability ∝ D(x)²,
  // D(x) = distance to the nearest centre chosen so far. Far-away points are likely picks → spread-out start.
  const C = [P[Math.floor(r() * P.length)].slice()];
  while (C.length < k) {
    const D = P.map(p => Math.min(...C.map(c => d2(p, c))));
    let t = r() * D.reduce((a, b) => a + b, 0), i = 0; while ((t -= D[i]) > 0 && i < P.length - 1) i++;
    C.push(P[i].slice());
  }
  return C;
}
const assign = (P, C) => P.map(p => { let best = 0, bd = Infinity; C.forEach((c, j) => { const d = d2(p, c); if (d < bd) { bd = d; best = j; } }); return best; });
// Mean of each cluster. An empty cluster keeps its old centroid (the mean of zero points is undefined).
function update(P, A, C) { return C.map((c, j) => { let sx = 0, sy = 0, n = 0; P.forEach((p, i) => { if (A[i] === j) { sx += p[0]; sy += p[1]; n++; } }); return n ? [sx / n, sy / n] : c.slice(); }); }
const inertia = (P, A, C) => P.reduce((s, p, i) => s + d2(p, C[A[i]]), 0);
function runKMeans(P, C0, maxIter = 100) {
  const H = [{ phase: 'init', it: 0, C: C0.map(c => c.slice()), A: null }];
  let C = C0, A = null;
  for (let it = 1; it <= maxIter; it++) {
    const A2 = assign(P, C);
    const changed = A ? A2.reduce((s, a, i) => s + (a !== A[i]), 0) : P.length;
    const conv = A !== null && changed === 0;
    H.push({ phase: 'assign', it, C: C.map(c => c.slice()), A: A2, prevA: A, changed, J: inertia(P, A2, C), converged: conv });
    if (conv) break;
    const C2 = update(P, A2, C);
    H.push({ phase: 'update', it, C: C2, A: A2, moved: Math.max(...C2.map((c, j) => Math.sqrt(d2(c, C[j])))), J: inertia(P, A2, C2), prevJ: inertia(P, A2, C) });
    C = C2; A = A2;
  }
  return H;
}
const finalJ = H => H[H.length - 1].J;
// Elbow: best (lowest) final J over 10 k-means++ starts, for k = 1..8.
const elbowFor = P => Array.from({ length: 8 }, (_, i) => Math.min(...Array.from({ length: 10 }, (_, s) => finalJ(runKMeans(P, initCentroids(P, i + 1, 'pp', s + 1))))));

/* ---------------------------------------------------------------------
   2. Colours (theme aware) and the shared scene renderer
   --------------------------------------------------------------------- */
const CAT = ['#22d3ee', '#a78bfa', '#34d399', '#f472b6', '#facc15', '#60a5fa', '#f87171', '#fb923c']; // orange last: it also means "update"
const hex = h => { h = h.replace('#', ''); if (h.length === 3) h = h.split('').map(c => c + c).join(''); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); };
const mix = (a, b, t) => { const A = hex(a), B = hex(b); return 'rgb(' + A.map((v, i) => Math.round(v * (1 - t) + B[i] * t)).join(',') + ')'; };
let PAL = palette(), COLS = [];
function refreshColors() {
  PAL = palette();
  COLS = CAT.map(c => (MLViz.theme() === 'light' && /^#/.test(PAL.text)) ? mix(c, PAL.text, 0.25) : c);
  const lg = document.getElementById('lg-clusters');
  if (lg) lg.style.background = 'linear-gradient(90deg,' + COLS.slice(0, 4).join(',') + ')';
}
refreshColors();
onTheme(() => { refreshColors(); });   // canvases redraw themselves via MLViz.canvas

// World [0,10]² → square plot area centred in the canvas (room at the top for the HUD).
function frame(w, h) {
  const padT = 50, pad = 18, padB = 28;
  const s = Math.max(40, Math.min(w - 2 * pad, h - padT - padB));
  const x0 = (w - s) / 2, y0 = padT + Math.max(0, (h - padT - padB - s) / 2);
  return { s, x0, y0, sx: x => x0 + x / 10 * s, sy: y => y0 + (1 - y / 10) * s, inv: (px, py) => [(px - x0) / s * 10, (1 - (py - y0) / s) * 10] };
}
const ease = t => 1 - Math.pow(1 - t, 3);
const alpha = (col, a) => col.startsWith('rgb(') ? col.replace('rgb(', 'rgba(').replace(')', ',' + a + ')') : col + Math.round(a * 255).toString(16).padStart(2, '0');

/* view = { P, H, idx, regions, trails, hideCentroids, hover, tween } */
function centroidsNow(v) {
  const C = v.H[v.idx].C;
  if (!v.tween) return C;
  const t = ease(Math.min(1, (performance.now() - v.tween.t0) / v.tween.dur));
  return C.map((c, j) => { const f = v.tween.from[j] || c; return [f[0] + (c[0] - f[0]) * t, f[1] + (c[1] - f[1]) * t]; });
}
function drawScene(ctx, w, h, v) {
  const F = frame(w, h), snap = v.H[v.idx], C = centroidsNow(v), k = C.length;
  // plot box + light grid
  ctx.strokeStyle = PAL.grid; ctx.lineWidth = 1;
  for (let g = 0; g <= 10; g++) { ctx.beginPath(); ctx.moveTo(F.sx(g), F.y0); ctx.lineTo(F.sx(g), F.y0 + F.s); ctx.moveTo(F.x0, F.sy(g)); ctx.lineTo(F.x0 + F.s, F.sy(g)); ctx.stroke(); }
  ctx.strokeStyle = PAL.border; ctx.strokeRect(F.x0, F.y0, F.s, F.s);
  // nearest-centroid regions (Voronoi cells): exactly the rule the assign step uses
  if (v.regions && !v.hideCentroids) {
    const cell = 7;
    for (let py = F.y0; py < F.y0 + F.s; py += cell) for (let px = F.x0; px < F.x0 + F.s; px += cell) {
      const p = F.inv(px + cell / 2, py + cell / 2); let best = 0, bd = Infinity;
      for (let j = 0; j < k; j++) { const d = d2(p, C[j]); if (d < bd) { bd = d; best = j; } }
      ctx.fillStyle = alpha(COLS[best], MLViz.theme() === 'light' ? 0.13 : 0.10);
      ctx.fillRect(px, py, Math.min(cell, F.x0 + F.s - px), Math.min(cell, F.y0 + F.s - py));
    }
  }
  // trails: every past centroid position, joined in order
  if (v.trails && !v.hideCentroids) {
    for (let j = 0; j < k; j++) {
      const pts = [v.H[0].C[j]];
      for (let q = 1; q <= v.idx; q++) if (v.H[q].phase === 'update') pts.push(v.H[q].C[j]);
      if (v.tween && snap.phase === 'update') pts[pts.length - 1] = C[j];
      ctx.strokeStyle = alpha(COLS[j], 0.75); ctx.lineWidth = 2; ctx.setLineDash([4, 4]);
      ctx.beginPath(); pts.forEach((p, q) => q ? ctx.lineTo(F.sx(p[0]), F.sy(p[1])) : ctx.moveTo(F.sx(p[0]), F.sy(p[1]))); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = alpha(COLS[j], 0.8);
      pts.slice(0, -1).forEach(p => { ctx.beginPath(); ctx.arc(F.sx(p[0]), F.sy(p[1]), 3, 0, 7); ctx.fill(); });
    }
  }
  // points: coloured by their current assignment, grey before the first assign
  const A = v.hideCentroids ? null : snap.A;
  v.P.forEach((p, i) => {
    ctx.beginPath(); ctx.arc(F.sx(p[0]), F.sy(p[1]), 4, 0, 7);
    ctx.fillStyle = A ? COLS[A[i]] : PAL.text3; ctx.globalAlpha = A ? 0.92 : 0.8; ctx.fill(); ctx.globalAlpha = 1;
  });
  // orange rings: points that switched cluster in this assign step
  if (snap.phase === 'assign' && snap.prevA && !v.hideCentroids) {
    ctx.strokeStyle = PAL.gradient; ctx.lineWidth = 2;
    v.P.forEach((p, i) => { if (snap.A[i] !== snap.prevA[i]) { ctx.beginPath(); ctx.arc(F.sx(p[0]), F.sy(p[1]), 7.5, 0, 7); ctx.stroke(); } });
  }
  if (v.hideCentroids) return;
  // hover: distance lines from the hovered point to every centroid
  if (v.hover != null && v.hover >= 0 && v.P[v.hover]) {
    const p = v.P[v.hover]; let best = 0; C.forEach((c, j) => { if (d2(p, c) < d2(p, C[best])) best = j; });
    C.forEach((c, j) => {
      ctx.strokeStyle = j === best ? COLS[j] : PAL.text3; ctx.lineWidth = j === best ? 2.5 : 1; ctx.setLineDash(j === best ? [] : [3, 4]);
      ctx.beginPath(); ctx.moveTo(F.sx(p[0]), F.sy(p[1])); ctx.lineTo(F.sx(c[0]), F.sy(c[1])); ctx.stroke();
    });
    ctx.setLineDash([]); ctx.strokeStyle = PAL.text; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(F.sx(p[0]), F.sy(p[1]), 7, 0, 7); ctx.stroke();
  }
  // update arrows: old centroid → new centroid (the mean)
  if (snap.phase === 'update' && v.idx > 0) {
    const prev = v.H[v.idx - 1].C;
    ctx.strokeStyle = PAL.gradient; ctx.fillStyle = PAL.gradient; ctx.lineWidth = 2.5;
    snap.C.forEach((c, j) => {
      const a = [F.sx(prev[j][0]), F.sy(prev[j][1])], b = [F.sx(c[0]), F.sy(c[1])], L = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (L < 18) return;
      const ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L, e = [b[0] - ux * 13, b[1] - uy * 13];
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(e[0], e[1]); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(e[0] + ux * 2, e[1] + uy * 2); ctx.lineTo(e[0] - ux * 9 - uy * 6, e[1] - uy * 9 + ux * 6); ctx.lineTo(e[0] - ux * 9 + uy * 6, e[1] - uy * 9 - ux * 6); ctx.closePath(); ctx.fill();
    });
  }
  // centroids: numbered discs (number + position, so colour is not the only cue)
  C.forEach((c, j) => {
    const x = F.sx(c[0]), y = F.sy(c[1]);
    ctx.beginPath(); ctx.arc(x, y, 12, 0, 7); ctx.fillStyle = COLS[j]; ctx.fill();
    ctx.lineWidth = 2.5; ctx.strokeStyle = PAL.surfaceSolid; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, 14.5, 0, 7); ctx.lineWidth = 1.2; ctx.strokeStyle = PAL.text; ctx.stroke();
    ctx.fillStyle = MLViz.theme() === 'light' ? '#ffffff' : PAL.bg; ctx.font = '700 12px Inter, system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(String(j + 1), x, y + 0.5);
  });
}
function hudHTML(v) {
  const s = v.H[v.idx], last = v.idx === v.H.length - 1 && s.converged;
  const phase = s.phase === 'init' ? 'Initialize' : s.phase === 'assign' ? 'Assign' : 'Update';
  return '<span class="pill">Iteration ' + s.it + '</span><span class="pill">' + phase + '</span>' +
    (s.J != null ? '<span class="pill"><i class="swatch" style="background:var(--c-loss)"></i>J = ' + s.J.toFixed(1) + '</span>' : '') +
    (last ? '<span class="pill status-ok">✓ Converged</span>' : '');
}

/* ---------------------------------------------------------------------
   3. Main lab: state, renderer bindings, controls
   --------------------------------------------------------------------- */
const S = { ds: 'blobs4', P: [], k: 4, init: 'random', seed: 1, C0: null, H: [], idx: 0, regions: true, trails: true, hover: -1, tween: null, elbow: [] };
const $ = id => document.getElementById(id);
const main = canvas($('kcv'), (ctx, w, h) => { if (S.H.length) drawScene(ctx, w, h, S); });
const jChart = canvas($('jcv'), drawJ);
const eChart = canvas($('ecv'), drawElbow);

// One rAF loop drives centroid tweens on both stages; it stops itself when nothing is moving.
const tweens = new Set();
const anim = loop(() => {
  for (const v of tweens) { if (!v.tween) { tweens.delete(v); continue; } v.redraw(); if (performance.now() - v.tween.t0 >= v.tween.dur) { v.tween = null; tweens.delete(v); v.redraw(); } }
  if (!tweens.size) anim.stop();
});
function startTween(v, from) {
  if (MLViz.reduceMotion) { v.tween = null; return; }
  v.tween = { from: from.map(c => c.slice()), t0: performance.now(), dur: 650 }; tweens.add(v); anim.start();
}
S.redraw = () => main.redraw();

function newStart() { S.C0 = initCentroids(S.P, S.k, S.init === 'pp' ? 'pp' : 'random', S.seed); }
function recompute(keepIdx) { S.H = runKMeans(S.P, S.C0); S.idx = keepIdx ? Math.min(S.idx, S.H.length - 1) : 0; S.tween = null; refreshMain(); }
function loadData() { S.P = DATASETS[S.ds](); S.elbow = elbowFor(S.P); }
function go(i, animate) {
  i = Math.max(0, Math.min(S.H.length - 1, i));
  const from = centroidsNow(S);
  const forwardUpdate = i === S.idx + 1 && S.H[i].phase === 'update';
  S.idx = i; S.tween = null;
  if (animate && forwardUpdate) startTween(S, from);
  refreshMain();
}
function refreshMain() {
  const s = S.H[S.idx], done = S.idx === S.H.length - 1;
  $('hud').innerHTML = hudHTML(S);
  $('ro-it').textContent = s.it;
  $('ro-phase').textContent = s.phase === 'init' ? 'Initialize' : s.phase === 'assign' ? 'Assign' : 'Update';
  $('ro-j').textContent = s.J != null ? s.J.toFixed(2) : '–';
  $('ro-changed').textContent = s.phase === 'assign' ? (s.prevA ? String(s.changed) : 'all (1st)') : '–';
  $('ro-moved').textContent = s.phase === 'update' ? s.moved.toFixed(3) : '–';
  const st = $('ro-status'); st.textContent = done && s.converged ? '✓ converged' : 'running'; st.classList.toggle('status-ok', !!(done && s.converged));
  const next = S.H[S.idx + 1];
  $('step').textContent = next ? 'Step: ' + next.phase + ' ▶' : 'Converged ✓';
  $('step').disabled = !next; $('end').disabled = !next; $('back').disabled = S.idx === 0;
  $('kcv').classList.toggle('grab', S.idx === 0);
  main.redraw(); jChart.redraw(); eChart.redraw(); updateLive();
  if (!next) stopPlay();
}

let playTimer = null;
function stopPlay() { clearInterval(playTimer); playTimer = null; $('play').setAttribute('aria-pressed', 'false'); $('play').textContent = '▶ Play'; }
function startPlay() {
  if (S.idx === S.H.length - 1) go(0);
  $('play').setAttribute('aria-pressed', 'true'); $('play').textContent = '❚❚ Pause';
  playTimer = setInterval(() => go(S.idx + 1, true), 900);
}
$('play').addEventListener('click', () => playTimer ? stopPlay() : startPlay());
$('step').addEventListener('click', () => { stopPlay(); go(S.idx + 1, true); });
$('back').addEventListener('click', () => { stopPlay(); go(S.idx - 1); });
$('end').addEventListener('click', () => { stopPlay(); go(S.H.length - 1); });
$('reset').addEventListener('click', () => { stopPlay(); go(0); });

const kCtl = range('k', { onInput: v => { S.k = Math.round(v); if (S.init === 'custom') { S.init = 'random'; $('init').value = 'random'; } stopPlay(); newStart(); recompute(); } });
const seedCtl = range('seed', { onInput: v => { S.seed = Math.round(v); if (S.init === 'custom') { S.init = 'random'; $('init').value = 'random'; } stopPlay(); newStart(); recompute(); } });
$('init').addEventListener('change', e => { S.init = e.target.value; stopPlay(); if (S.init !== 'custom') newStart(); recompute(); });
$('ds').addEventListener('change', e => { S.ds = DATASETS[e.target.value] ? e.target.value : 'blobs4'; stopPlay(); loadData(); if (S.init === 'custom') { S.init = 'random'; $('init').value = 'random'; } newStart(); recompute(); });
$('regions').addEventListener('change', e => { S.regions = e.target.checked; main.redraw(); });
$('trails').addEventListener('change', e => { S.trails = e.target.checked; main.redraw(); });

// Pointer: hover = distances, drag a centroid at iteration 0 = custom start, click empty space = add a point.
let drag = -1, downAt = null;
function hit(e) {
  const r = $('kcv').getBoundingClientRect(), F = frame(r.width, r.height), px = e.clientX - r.left, py = e.clientY - r.top;
  const C = S.H[S.idx].C;
  let cj = -1; C.forEach((c, j) => { if (Math.hypot(F.sx(c[0]) - px, F.sy(c[1]) - py) < 16) cj = j; });
  let pi = -1, pd = 14; S.P.forEach((p, i) => { const d = Math.hypot(F.sx(p[0]) - px, F.sy(p[1]) - py); if (d < pd) { pd = d; pi = i; } });
  return { F, px, py, cj, pi, inside: px >= F.x0 && px <= F.x0 + F.s && py >= F.y0 && py <= F.y0 + F.s };
}
const fmt2 = p => '(' + p[0].toFixed(2) + ', ' + p[1].toFixed(2) + ')';
$('kcv').addEventListener('pointerdown', e => {
  const h = hit(e); downAt = [e.clientX, e.clientY];
  if (h.cj >= 0 && S.idx === 0) { drag = h.cj; $('kcv').setPointerCapture(e.pointerId); $('kcv').classList.add('grabbing'); stopPlay(); }
});
$('kcv').addEventListener('pointermove', e => {
  const h = hit(e);
  if (drag >= 0) {
    const w = h.F.inv(h.px, h.py); S.C0[drag] = [Math.min(10, Math.max(0, w[0])), Math.min(10, Math.max(0, w[1]))];
    S.init = 'custom'; $('init').value = 'custom'; recompute(); tip.hide(); return;
  }
  const C = S.H[S.idx].C, s = S.H[S.idx];
  if (h.cj >= 0) {
    const n = s.A ? s.A.filter(a => a === h.cj).length : 0;
    tip.show(e.clientX, e.clientY, '<b>Centroid μ' + (h.cj + 1) + '</b> at ' + fmt2(C[h.cj]) + (s.A ? '<br>' + n + ' points assigned' + (n === 0 ? ' (empty cluster: it stays put)' : '') : '') + (S.idx === 0 ? '<br>Drag to move this starting centroid.' : ''));
    if (S.hover !== -1) { S.hover = -1; main.redraw(); } return;
  }
  if (h.pi !== S.hover) { S.hover = h.pi; main.redraw(); }
  if (h.pi >= 0) {
    const p = S.P[h.pi], ds = C.map(c => d2(p, c)), best = ds.indexOf(Math.min(...ds));
    tip.show(e.clientX, e.clientY, '<b>Point x' + (h.pi + 1) + '</b> ' + fmt2(p) + '<br>' + ds.map((d, j) => (j === best ? '<b>' : '') + '‖x − μ' + (j + 1) + '‖² = ' + d.toFixed(2) + (j === best ? ' ← nearest</b>' : '')).join('<br>') +
      (s.A ? '<br>Currently in cluster ' + (s.A[h.pi] + 1) + (s.A[h.pi] !== best ? ' (will switch at the next assign)' : '') : '<br>Not assigned yet'));
  } else tip.hide();
});
$('kcv').addEventListener('pointerup', e => {
  if (drag >= 0) { drag = -1; $('kcv').classList.remove('grabbing'); return; }
  const h = hit(e);
  if (downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) < 6 && h.inside && h.cj < 0 && S.P.length < 400) {
    const w = h.F.inv(h.px, h.py); S.P.push([Math.min(9.9, Math.max(0.1, w[0])), Math.min(9.9, Math.max(0.1, w[1]))]);
    S.elbow = elbowFor(S.P); stopPlay(); recompute();   // same starting centroids, rerun from iteration 0
  }
  downAt = null;
});
$('kcv').addEventListener('pointerleave', () => { tip.hide(); if (S.hover !== -1) { S.hover = -1; main.redraw(); } });

/* Small charts (pink = loss) */
function axes(ctx, w, h, yMax, xLabel) {
  const L = 52, R = 12, T = 12, B = 38;
  ctx.strokeStyle = PAL.border; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, h - B); ctx.lineTo(w - R, h - B); ctx.stroke();
  ctx.fillStyle = PAL.text3; ctx.font = '500 12px Inter, system-ui'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  [0, 0.5, 1].forEach(f => { const y = h - B - f * (h - B - T); ctx.fillText(Math.round(yMax * f), L - 6, y); ctx.strokeStyle = PAL.grid; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke(); });
  ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic'; ctx.fillText(xLabel, (L + w - R) / 2, h - 6);
  return { L, R, T, B, sy: v => h - B - v / yMax * (h - B - T) };
}
function drawJ(ctx, w, h) {
  if (!S.H.length) return;
  const pts = S.H.slice(1), yMax = Math.max(1, ...pts.map(s => s.J)) * 1.05, n = Math.max(pts.length, 6);
  const A = axes(ctx, w, h, yMax, 'step (assign / update)');
  const sx = i => A.L + 14 + i / (n - 1) * (w - A.R - A.L - 28);
  const upto = S.idx - 1;   // pts[i] is snapshot i+1
  if (upto < 0) { ctx.fillStyle = PAL.text3; ctx.textAlign = 'center'; ctx.fillText('Press Step to start', (A.L + w) / 2, h / 2); return; }
  ctx.strokeStyle = PAL.loss; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i <= upto; i++) { const x = sx(i), y = A.sy(pts[i].J); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } ctx.stroke();
  ctx.fillStyle = PAL.loss;
  for (let i = 0; i <= upto; i++) { const x = sx(i), y = A.sy(pts[i].J); ctx.beginPath(); if (pts[i].phase === 'assign') ctx.arc(x, y, 3.5, 0, 7); else ctx.rect(x - 3.5, y - 3.5, 7, 7); ctx.fill(); }
  ctx.strokeStyle = PAL.text; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(sx(upto), A.sy(pts[upto].J), 7, 0, 7); ctx.stroke();
}
function drawElbow(ctx, w, h) {
  if (!S.elbow.length) return;
  const fj = finalJ(S.H), yMax = Math.max(...S.elbow, fj) * 1.05;
  const A = axes(ctx, w, h, yMax, 'k');
  const sx = k => A.L + 16 + (k - 1) / 7 * (w - A.R - A.L - 32);
  ctx.strokeStyle = PAL.loss; ctx.lineWidth = 2; ctx.beginPath(); S.elbow.forEach((v, i) => i ? ctx.lineTo(sx(i + 1), A.sy(v)) : ctx.moveTo(sx(1), A.sy(v))); ctx.stroke();
  S.elbow.forEach((v, i) => { ctx.fillStyle = i + 1 === S.k ? PAL.loss : alpha(PAL.loss, 0.55); ctx.beginPath(); ctx.arc(sx(i + 1), A.sy(v), i + 1 === S.k ? 5 : 3.5, 0, 7); ctx.fill();
    ctx.fillStyle = PAL.text3; ctx.textAlign = 'center'; ctx.fillText(String(i + 1), sx(i + 1), h - A.B + 15); });
  ctx.strokeStyle = PAL.text; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(sx(S.k), A.sy(fj), 9, 0, 7); ctx.stroke();
  const label = 'this run: ' + fj.toFixed(0); ctx.font = '600 12px Inter, system-ui'; ctx.fillStyle = PAL.text; ctx.textBaseline = 'middle';
  const lw = ctx.measureText(label).width, right = sx(S.k) + 14 + lw <= w - A.R;
  ctx.textAlign = right ? 'left' : 'right'; ctx.fillText(label, right ? sx(S.k) + 14 : sx(S.k) - 14, Math.max(A.T + 6, A.sy(fj) - 14));
}

/* Live math card: real numbers from the current lab state */
function updateLive() {
  const s = S.H[S.idx];
  $('live-where').textContent = 'iteration ' + s.it + ', after ' + (s.phase === 'init' ? 'initialization' : s.phase === 'assign' ? 'the assign step' : 'the update step');
  tex($('live-j'), s.J != null ? 'J = \\sum_{i=1}^{' + S.P.length + '} \\lVert x_i - \\mu_{c_i} \\rVert^2 = ' + s.J.toFixed(2) : 'J \\text{ is defined once points are assigned}', true);
  const p = S.P[0], ds = s.C.map(c => d2(p, c)), best = ds.indexOf(Math.min(...ds));
  $('live-pt').innerHTML = '<span style="font-family:var(--mono)">x₁ = ' + fmt2(p) + '</span>';
  $('live-dist').innerHTML = '<div style="overflow-x:auto"><table class="mat dist-tbl"><tr>' + ds.map((_, j) => '<td>μ' + (j + 1) + '</td>').join('') + '</tr><tr>' +
    ds.map((d, j) => '<td class="' + (j === best ? 'min' : '') + '">' + d.toFixed(2) + '</td>').join('') + '</tr></table></div>';
  $('live-note').textContent = 'Smallest is μ' + (best + 1) + ', so the next assign step puts x₁ in cluster ' + (best + 1) + '. Hover any point in the lab to see the same numbers for it.';
}

/* ---------------------------------------------------------------------
   4. Step-by-step section: a fixed run (4 blobs, k = 4, random start #1)
   --------------------------------------------------------------------- */
const T = { P: DATASETS.blobs4(), idx: 0, regions: true, trails: true, hover: -1, tween: null, hideCentroids: true };
T.H = runKMeans(T.P, initCentroids(T.P, 4, 'random', 1));
const stepCv = canvas($('scv'), (ctx, w, h) => drawScene(ctx, w, h, T));
T.redraw = () => stepCv.redraw();
// how many starting centroids sit in the bottom-left blob (centre ≈ (2.8, 2.6)); computed, not typed
const inBL = T.H[0].C.filter(c => Math.hypot(c[0] - 2.8, c[1] - 2.6) < 1.6).length;
const topIdx = T.H[0].C.map((c, j) => c[1] > 5 ? j : -1).filter(j => j >= 0), nTop = topIdx.length, topJ = topIdx[0];
const fJ = v => v.toFixed(1);
const steps = [{ title: 'The data', text: T.P.length + ' points with no labels. k-means only sees their coordinates. We ask for $k = 4$ clusters.', snap: 0, hide: true }];
T.H.forEach((s, q) => {
  if (s.phase === 'init') steps.push({ title: 'Initialize: pick 4 random points', text: 'Four data points become the starting centroids $\\mu_1 \\dots \\mu_4$. An unlucky start: ' + inBL + ' of them land in the same bottom-left blob, and only ' + nTop + ' sits in the top half.', snap: q });
  else if (s.phase === 'assign' && !s.prevA) steps.push({ title: 'Iteration 1 · Assign', text: 'Every point joins its nearest centroid (the shaded regions). The lone top-half centroid μ' + (topJ + 1) + ' collects ' + s.A.filter(a => a === topJ).length + ' points; the crowded bottom-left centroids split the rest. $J = ' + fJ(s.J) + '$.', snap: q });
  else if (s.phase === 'assign' && s.converged) steps.push({ title: 'Iteration ' + s.it + ' · Assign: nothing changes', text: '0 points switch, so the centroids would not move again. <strong>Converged</strong> after ' + (s.it - 1) + ' updates with $J = ' + fJ(s.J) + '$, down from ' + fJ(T.H[1].J) + ' after the first assign.', snap: q });
  else if (s.phase === 'assign') steps.push({ title: 'Iteration ' + s.it + ' · Assign', text: '<strong>' + s.changed + ' points</strong> found a closer centroid and switched (orange rings). $J$ drops to ' + fJ(s.J) + '.', snap: q });
  else steps.push({ title: 'Iteration ' + s.it + ' · Update', text: 'Each centroid moves to the mean of its points (orange arrows); the biggest move is ' + s.moved.toFixed(2) + ' units. $J$: ' + fJ(s.prevJ) + ' → ' + fJ(s.J) + '. Points whose colour no longer matches their shaded region will switch next.', snap: q });
});
steps.forEach(st => { st.enter = () => {
  const from = centroidsNow(T), fwd = st.snap === T.idx + 1 && T.H[st.snap].phase === 'update' && !T.hideCentroids;
  T.idx = st.snap; T.hideCentroids = !!st.hide; T.tween = null;
  if (fwd) startTween(T, from);
  $('shud').innerHTML = st.hide ? '<span class="pill">' + T.P.length + ' unlabeled points</span>' : hudHTML(T);
  stepCv.redraw();
}; });
new Stepper($('stepper'), steps, { interval: 2000, onReset: () => { T.tween = null; } });

/* ---------------------------------------------------------------------
   5. Try it: coffee-shop customers (editable), k-means++ best of 5
   --------------------------------------------------------------------- */
const CUST = [['Ana', 2, 14.5], ['Ben', 3, 12.0], ['Chloe', 1, 16.0], ['Dev', 18, 4.2], ['Eva', 20, 3.8], ['Femi', 16, 4.5], ['Gus', 9, 8.0], ['Hana', 10, 7.5], ['Ivo', 8, 9.0], ['Jun', 22, 3.5]];
const tbody = document.querySelector('#cust-table tbody');
tbody.innerHTML = CUST.map((c, i) => '<tr><td>' + c[0] + '</td>' +
  '<td><input type="number" min="0" max="31" step="1" value="' + c[1] + '" data-i="' + i + '" data-f="1" aria-label="' + c[0] + ' visits per month"></td>' +
  '<td><input type="number" min="0" max="40" step="0.5" value="' + c[2] + '" data-i="' + i + '" data-f="2" aria-label="' + c[0] + ' average spend in euros"></td>' +
  '<td><span class="seg" id="seg-' + i + '"></span></td></tr>').join('');
let CR = null;
function clusterCustomers() {
  const k = Math.max(1, Math.min(4, parseInt($('ck').value, 10) || 3));
  const P = CUST.map(c => [c[1], c[2]]);
  let best = null;
  for (let s = 1; s <= 5; s++) { const H = runKMeans(P, initCentroids(P, k, 'pp', s)); const L = H[H.length - 1]; if (!best || L.J < best.J - 1e-9) best = { J: L.J, A: L.A, C: L.C, it: L.it }; }
  // relabel clusters by ascending visits so colours are stable as you edit
  const order = best.C.map((c, j) => j).sort((a, b) => best.C[a][0] - best.C[b][0]), rel = order.map((_, r) => order.indexOf(r));
  CR = { P, k, J: best.J, A: best.A.map(a => rel[a]), C: order.map(j => best.C[j]) };
  CUST.forEach((c, i) => { $('seg-' + i).innerHTML = '<i class="swatch" style="background:' + COLS[CR.A[i]] + '"></i>Segment ' + (CR.A[i] + 1); });
  $('seg-list').innerHTML = CR.C.map((c, j) => { const n = CR.A.filter(a => a === j).length;
    return '<li><i class="swatch" style="background:' + COLS[j] + '"></i><span><strong>Segment ' + (j + 1) + '</strong> · ' + n + ' customer' + (n === 1 ? '' : 's') + ' · centroid ' + c[0].toFixed(1) + ' visits, €' + c[1].toFixed(2) + '</span></li>'; }).join('') +
    '<li style="color:var(--text-3)">Inertia J = ' + CR.J.toFixed(2) + '</li>';
  custCv.redraw();
}
const custCv = canvas($('ccv'), (ctx, w, h) => {
  if (!CR) return;
  const xMax = Math.max(25, ...CR.P.map(p => p[0] + 1)), yMax = Math.max(20, ...CR.P.map(p => p[1] + 1));
  const L = 40, R = 12, Tp = 10, B = 32, sx = x => L + x / xMax * (w - L - R), sy = y => h - B - y / yMax * (h - B - Tp);
  ctx.strokeStyle = PAL.border; ctx.beginPath(); ctx.moveTo(L, Tp); ctx.lineTo(L, h - B); ctx.lineTo(w - R, h - B); ctx.stroke();
  ctx.fillStyle = PAL.text3; ctx.font = '500 12px Inter, system-ui'; ctx.textAlign = 'center'; ctx.fillText('visits / month', (L + w - R) / 2, h - 6);
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; [0, 10, 20].forEach(v => { if (v <= yMax) ctx.fillText('€' + v, L - 5, sy(v)); });
  ctx.textAlign = 'center'; ctx.textBaseline = 'top'; [0, 10, 20].forEach(v => ctx.fillText(String(v), sx(v), h - B + 3));
  CR.P.forEach((p, i) => { ctx.fillStyle = COLS[CR.A[i]]; ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 5, 0, 7); ctx.fill(); });
  CR.C.forEach((c, j) => { ctx.strokeStyle = COLS[j]; ctx.lineWidth = 2.5; const x = sx(c[0]), y = sy(c[1]);
    ctx.beginPath(); ctx.moveTo(x - 7, y - 7); ctx.lineTo(x + 7, y + 7); ctx.moveTo(x + 7, y - 7); ctx.lineTo(x - 7, y + 7); ctx.stroke(); });
});
tbody.addEventListener('input', e => {
  const el = e.target; if (!el.dataset || el.dataset.i == null) return;
  const i = +el.dataset.i, f = +el.dataset.f, v = parseFloat(el.value);
  if (!isFinite(v)) return;                                   // ignore half-typed / empty input, keep last good value
  CUST[i][f] = Math.min(f === 1 ? 31 : 40, Math.max(0, v));
  clusterCustomers();
});
$('ck').addEventListener('change', clusterCustomers);
onTheme(() => { clusterCustomers(); });

/* ---------------------------------------------------------------------
   6. Quiz
   --------------------------------------------------------------------- */
quiz($('quiz-box'), [
  { q: 'Predict: in the lab, set k = 1 and press Step twice (assign, then update). Where does the single centroid end up?',
    options: ['Exactly where it started', 'At the mean (average) of all the points', 'On the data point farthest from the start', 'It keeps moving forever'], answer: 1,
    why: 'With one cluster every point is in $S_1$, so the update puts $\\mu_1$ at the mean of all points. The next assign changes nothing, so the run converges right there. Try it with the k slider.' },
  { q: 'Can the inertia $J$ ever go up from one step to the next?',
    options: ['Yes, on the update step', 'Yes, on the assign step', 'No: each step can only lower J or keep it the same', 'Only when k is large'], answer: 2,
    why: 'Assigning each point to its nearest centroid can only shrink its distance, and moving a centroid to the mean minimises the summed squared distance of its points. Watch the pink "Inertia J at each step" chart: it never rises.' },
  { q: 'Predict: 4 blobs, k = 4, Random data points, then set Random start # to 10 and press To end. What happens?',
    options: ['It finds the four blobs, just like start #1', 'Two centroids split the top-right blob and one centroid covers both bottom blobs; J ends around 562 instead of about 167', 'It never converges', 'One cluster ends up empty'], answer: 1,
    why: 'k-means only finds a <em>local</em> minimum. Start #10 gets stuck with J ≈ 562 (the ring sits far above the elbow dot at k = 4). That is why practitioners use k-means++ and several restarts, keeping the lowest J.' },
  { q: 'Switch the dataset to Two moons and set k = 2. Does k-means separate the two moons?',
    options: ['Yes, perfectly', 'No: it cuts the data with a straight boundary, so about a quarter of the points end up grouped with the wrong moon', 'It refuses to converge on curved data'], answer: 1,
    why: 'The boundary between two centroids is the straight perpendicular bisector (look at the shaded regions), so k-means can only make convex clusters. For curved shapes use DBSCAN or spectral clustering.' },
  { q: 'For the 4-blob data, the elbow chart shows best final J ≈ 2029, 1088, 578, 167, 146, 131 for k = 1…6. Which k is the most sensible choice?',
    options: ['k = 2', 'k = 4', 'k = 6', 'The largest k, because J is lowest'], answer: 1,
    why: 'J always falls as k grows (k = n would give J = 0), so "lowest J" is not the goal. The big drop stops at k = 4 (578 → 167, then only → 146): that bend is the elbow.' },
]);

/* start */
loadData(); newStart(); recompute();
clusterCustomers();
MLViz.ready();
