/* Transformer series: THE MODEL. One tiny encoder–decoder, trained on 7 toy sentence pairs (ml-viz/src/transformer/train.py),
   every weight rounded to one decimal. Every number in every episode is computed here, live, from these weights.
   Shared by all episodes: edit ml-viz/src/transformer/model.js, then run node ml-viz/src/transformer/sync-core.mjs.
   Convention: batch-first with B = 1 dropped. X is (L, d_model); a row is one token; matrices act on the right (X W). */
const TF = (() => {
  const M = __WEIGHTS__;
  const VOCAB = M.vocab, ID = Object.fromEntries(M.vocab.map((w, i) => [w, i]));
  const C = M.config, D = C.d_model, H = C.h, DK = C.d_k, DFF = C.d_ff, EPS = C.eps;
  const PAD = 0, BOS = 1, EOS = 2;
  // ---- linear algebra on plain arrays ----
  const mm = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0)));
  const T = A => A[0].map((_, j) => A.map(r => r[j]));
  const add = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
  const sc = (A, s) => A.map(r => r.map(v => v * s));
  const cols = (A, a, b) => A.map(r => r.slice(a, b));
  const zeros = (r, c) => Array.from({ length: r }, () => Array(c).fill(0));
  const lerpM = (A, B, t) => A.map((r, i) => r.map((v, j) => v + (B[i][j] - v) * t));
  const softmax = z => { const f = z.filter(Number.isFinite); if (!f.length) return z.map(() => 0);
    const m = Math.max(...f), e = z.map(v => Number.isFinite(v) ? Math.exp(v - m) : 0), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
  const ids = s => s.trim().split(/\s+/).map(w => ID[w]);
  const words = a => a.map(i => VOCAB[i]);
  // ---- the pieces ----
  function pe(L, d = D) {                // sinusoidal positional encoding (Vaswani et al. 2017, § 3.5)
    return Array.from({ length: L }, (_, pos) => Array.from({ length: d }, (_, j) => {
      const i = j - (j % 2), ang = pos / Math.pow(10000, i / d); return j % 2 ? Math.cos(ang) : Math.sin(ang); }));
  }
  function embedTok(a, W = M.weights) { return a.map(t => W.E[t].map(v => v * Math.sqrt(D))); }   // E[id] · √d_model
  function embed(a, o = {}) { const W = o.W || M.weights, e = embedTok(a, W), p = pe(a.length), al = o.pos ?? 1;
    return e.map((r, i) => r.map((v, j) => v + al * p[i][j])); }
  function layernorm(x, q) {               // per row (per token): over the d_model features
    const mu = x.map(mean), va = x.map((r, i) => mean(r.map(v => (v - mu[i]) ** 2)));
    const hat = x.map((r, i) => r.map(v => (v - mu[i]) / Math.sqrt(va[i] + EPS)));
    return { mu, va, hat, out: hat.map(r => r.map((v, j) => q.g[j] * v + q.b[j])) };
  }
  // keep[i][j] = true where query i may attend to key j
  function mha(xq, xkv, q, keep, o = {}) {
    const h = o.h || H, dk = D / h, s = o.scale ?? 1 / Math.sqrt(dk);
    const Q = mm(xq, q.Wq), K = mm(xkv, q.Wk), V = mm(xkv, q.Wv), heads = [];
    for (let k = 0; k < h; k++) {
      const Qh = cols(Q, k * dk, (k + 1) * dk), Kh = cols(K, k * dk, (k + 1) * dk), Vh = cols(V, k * dk, (k + 1) * dk);
      const raw = mm(Qh, T(Kh)), scaled = sc(raw, s);
      const masked = scaled.map((r, i) => r.map((v, j) => keep && !keep[i][j] ? -Infinity : v));
      const A = masked.map(softmax), out = mm(A, Vh);
      heads.push({ Q: Qh, K: Kh, V: Vh, raw, scaled, masked, A, out });
    }
    const cat = heads[0].out.map((_, i) => heads.flatMap(hd => hd.out[i])), out = mm(cat, q.Wo);
    return { Q, K, V, heads, cat, out };
  }
  function ffn(x, q) { const pre = add(mm(x, q.W1), x.map(() => q.b1)), hid = pre.map(r => r.map(v => Math.max(0, v)));
    return { pre, hid, out: add(mm(hid, q.W2), x.map(() => q.b2)) }; }
  const padKeep = (Lq, src) => Array.from({ length: Lq }, () => src.map(t => t !== PAD));
  const causalKeep = L => Array.from({ length: L }, (_, i) => Array.from({ length: L }, (_, j) => j <= i));
  // ---- encoder (post-LayerNorm, as in the 2017 paper) ----
  function encode(src, o = {}) {
    const W = o.W || M.weights, x0 = embed(src, o), layers = []; let x = x0;
    const keep = o.keep || (o.noPadMask ? null : padKeep(src.length, src));
    (W.enc.slice(0, o.layers ?? W.enc.length)).forEach(l => {
      const t = { in: x }; t.att = mha(x, x, l.att, keep, o);
      t.res1 = o.noRes ? t.att.out : add(x, t.att.out); t.ln1 = layernorm(t.res1, l.ln1); x = t.ln1.out;
      t.ffn = ffn(x, l.ffn); t.res2 = o.noRes ? t.ffn.out : add(x, t.ffn.out); t.ln2 = layernorm(t.res2, l.ln2); x = t.ln2.out;
      layers.push(t);
    });
    return { x0, layers, out: x };
  }
  // ---- decoder: masked self-attention, cross-attention, FFN; logits through the tied embedding ----
  function decode(din, mem, src, o = {}) {
    const W = o.W || M.weights, y0 = embed(din, o), layers = []; let y = y0;
    const self = o.selfKeep || (o.noCausal ? null : causalKeep(din.length)), cross = padKeep(din.length, src);
    W.dec.forEach(l => {
      const t = { in: y }; t.self = mha(y, y, l.self, self, o); t.res1 = add(y, t.self.out); t.ln1 = layernorm(t.res1, l.ln1); y = t.ln1.out;
      t.cross = mha(y, mem, l.cross, cross, o); t.res2 = add(y, t.cross.out); t.ln2 = layernorm(t.res2, l.ln2); y = t.ln2.out;
      t.ffn = ffn(y, l.ffn); t.res3 = add(y, t.ffn.out); t.ln3 = layernorm(t.res3, l.ln3); y = t.ln3.out;
      layers.push(t);
    });
    const logits = mm(y, T(W.E));
    return { y0, layers, out: y, logits, probs: logits.map(softmax) };
  }
  // ---- generation: greedy (argmax) or sampling with temperature (seeded, so it replays exactly) ----
  function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function generate(src, o = {}) {
    const mem = encode(src, o).out, din = [BOS], steps = [], R = o.temp ? rng(o.seed ?? 1) : null;
    for (let s = 0; s < (o.max ?? 6); s++) {
      const d = decode(din, mem, src, o), lg = d.logits[d.logits.length - 1];
      const p = o.temp ? softmax(lg.map(v => v / o.temp)) : softmax(lg);
      let nx; if (R) { let u = R(), c = 0; nx = p.findIndex(v => (c += v) >= u); if (nx < 0) nx = p.length - 1; }
      else nx = lg.indexOf(Math.max(...lg));
      steps.push({ din: [...din], logits: lg, probs: p, next: nx }); din.push(nx); if (nx === EOS) break;
    }
    return { steps, out: din.slice(1), text: words(din.slice(1).filter(t => t !== EOS)).join(' ') };
  }
  const xent = (p, target) => -Math.log(p[target]);
  return { M, W: M.weights, W0: M.init_weights, VOCAB, ID, D, H, DK, DFF, EPS, PAD, BOS, EOS, PAIRS: M.pairs,
    mm, T, add, sc, cols, zeros, lerpM, softmax, mean, ids, words, pe, embedTok, embed, layernorm, mha, ffn,
    padKeep, causalKeep, encode, decode, generate, rng, xent };
})();
// number formatting: a real minus sign, fixed decimals (toFixed rounds like the lab's check() helper)
const fmt = (v, d = 2) => (v < 0 && Math.abs(v).toFixed(d) !== (0).toFixed(d) ? '−' : '') + Math.abs(v).toFixed(d);
const fmtS = (v, d = 2) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d);
const vec = (r, d = 2) => '(' + r.map(v => fmt(v, d)).join(', ') + ')';
const texNum = (v, d = 2) => (v < 0 && Math.abs(v).toFixed(d) !== (0).toFixed(d) ? '-' : '') + Math.abs(v).toFixed(d);
// a matrix as KaTeX: texMat(A, 2, '#58C4DD') or with a per-cell colour function (i, j) => '#hex' | null
function texMat(A, d = 2, color = null) {
  const cell = (v, i, j) => { const s = Number.isFinite(v) ? texNum(v, d) : (v < 0 ? '-\\infty' : '\\infty');
    const c = typeof color === 'function' ? color(i, j) : color; return c ? `\\textcolor{${c}}{${s}}` : s; };
  return '\\begin{bmatrix}' + A.map((r, i) => r.map((v, j) => cell(v, i, j)).join(' & ')).join(' \\\\ ') + '\\end{bmatrix}';
}
