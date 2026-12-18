function rng(seed){var a=seed>>>0;var r=function(){a|=0;a=a+0x6D2B79F5|0;var t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};r.normal=function(){var u=1-r(),v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};return r;}
const clampW = v => Math.min(9.8, Math.max(0.2, v));
const blob = (r, cx, cy, s, n) => Array.from({length:n}, () => [clampW(cx + s*r.normal()), clampW(cy + s*r.normal())]);
const DATASETS = {
  blobs4: () => { const r = rng(11); return [...blob(r,2.6,7.4,0.75,40), ...blob(r,7.4,7.8,0.85,40), ...blob(r,2.8,2.6,0.9,40), ...blob(r,7.3,2.9,0.7,40)]; },
  uneven: () => { const r = rng(23); return [...blob(r,3.4,5.0,1.25,110), ...blob(r,7.9,7.6,0.45,25), ...blob(r,7.9,2.6,0.45,25)]; },
  uniform: () => { const r = rng(5); return Array.from({length:150}, () => [0.5 + 9*r(), 0.5 + 9*r()]); },
  moons: () => { const r = rng(9); return Array.from({length:160}, (_, i) => { const y = i % 2, t = r()*Math.PI;
      const p = y ? [1 - Math.cos(t), 0.5 - Math.sin(t)] : [Math.cos(t), Math.sin(t)];
      return [clampW(5 + 2.9*(p[0]-0.5) + 0.25*r.normal()), clampW(5.2 + 2.9*(p[1]-0.25) + 0.25*r.normal())]; }); },
};
const d2 = (a, b) => (a[0]-b[0])**2 + (a[1]-b[1])**2;
function initCentroids(P, k, method, seed) {
  const r = rng(seed * 7919 + k);
  if (method === 'random') {             // Forgy: k distinct data points chosen uniformly at random
    const idx = P.map((_, i) => i);
    for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (idx.length - i)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    return idx.slice(0, k).map(i => P[i].slice());
  }
  const C = [P[Math.floor(r() * P.length)].slice()];  // k-means++: next centre drawn with prob ∝ D(x)^2
  while (C.length < k) {
    const D = P.map(p => Math.min(...C.map(c => d2(p, c))));
    let t = r() * D.reduce((a, b) => a + b, 0), i = 0; while ((t -= D[i]) > 0 && i < P.length - 1) i++;
    C.push(P[i].slice());
  }
  return C;
}
const assign = (P, C) => P.map(p => { let best = 0, bd = Infinity; C.forEach((c, j) => { const d = d2(p, c); if (d < bd) { bd = d; best = j; } }); return best; });
function update(P, A, C) { return C.map((c, j) => { let sx = 0, sy = 0, n = 0; P.forEach((p, i) => { if (A[i] === j) { sx += p[0]; sy += p[1]; n++; } }); return n ? [sx/n, sy/n] : c.slice(); }); }
const inertia = (P, A, C) => P.reduce((s, p, i) => s + d2(p, C[A[i]]), 0);
// Whole run as a list of snapshots: init, then (assign, update) pairs until an assign changes nothing.
function runKMeans(P, C0, maxIter = 60) {
  const H = [{ phase: 'init', it: 0, C: C0.map(c => c.slice()), A: null }];
  let C = C0, A = null;
  for (let it = 1; it <= maxIter; it++) {
    const A2 = assign(P, C);
    const changed = A ? A2.reduce((s, a, i) => s + (a !== A[i]), 0) : P.length;
    const J = inertia(P, A2, C);
    const conv = A !== null && changed === 0;
    H.push({ phase: 'assign', it, C: C.map(c => c.slice()), A: A2, changed, J, converged: conv, prevJ: H[H.length-1].J });
    if (conv) break;
    const C2 = update(P, A2, C);
    const moved = Math.max(...C2.map((c, j) => Math.sqrt(d2(c, C[j]))));
    H.push({ phase: 'update', it, C: C2, A: A2, J: inertia(P, A2, C2), moved, prevJ: J, empty: C2.map((_, j) => !A2.includes(j)) });
    C = C2; A = A2;
  }
  return H;
}
if (typeof module !== 'undefined') module.exports = { DATASETS, initCentroids, runKMeans, assign, inertia, rng };
