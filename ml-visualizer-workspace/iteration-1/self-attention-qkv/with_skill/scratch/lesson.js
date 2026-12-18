const { palette, onTheme, canvas, range, Stepper, loop, tip, quiz, tex, rng } = MLViz;

/* ---------- 1. Simulation model ------------------------------------------------
   Row-vector convention throughout (like the paper): X is n×d_model, Q = X·W_Q.
   Embeddings have 4 interpretable features so the attention pattern is readable:
     [noun, verb, function-word, animate]
   W_Q says what each feature *looks for*  -> query dims  [want-noun, want-verb, want-animate]
   W_K says what each feature *advertises* -> key dims    [is-noun,   is-verb,   is-animate]
   W_V says what each feature *hands over* -> value dims  [thing,     action,    alive]
   These are hand-designed (not trained), which the UI says explicitly.               */
const FEATS = ['noun', 'verb', 'func', 'anim'];
const DMODEL = 4, DK = 3;
const QDIMS = ['want-noun', 'want-verb', 'want-anim'], KDIMS = ['is-noun', 'is-verb', 'is-anim'], VDIMS = ['thing', 'action', 'alive'];
const WQ = [[0, 2, 0],   // noun  -> looks for a verb
            [1, 0, 2],   // verb  -> looks for a noun, especially an animate one (its subject)
            [2, 0, 0],   // func  -> looks for a noun
            [0, 1, 0]];  // anim  -> a little extra interest in verbs
const WK = [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]];   // function words advertise nothing
const WV = [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]];   // ...and carry no content in this toy

const VOCAB = {};
const add = (words, v) => words.split(' ').forEach(w => (VOCAB[w] = v));
add('cat dog bird girl boy man woman teacher student fish mouse horse', [1, 0, 0, 1]);    // animate nouns
add('mat ball book tree house car food apple park table door river', [1, 0, 0, 0]);      // inanimate nouns
add('sat ran ate saw chased read likes sleeps jumped found is was', [0, 1, 0, 0]);        // verbs
add('the a an this that', [0, 0, 1, 0]);                                                  // determiners
add('on in under at with to of near over', [0, 0.3, 1, 0]);                               // prepositions (lean toward verbs)
const VOCAB_SIZE = Object.keys(VOCAB).length;

function hash(s) { let h = 2166136261; for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
function embed(word) {
  if (VOCAB[word]) return { vec: VOCAB[word].slice(), known: true };
  const r = rng(hash(word));                        // unknown word: seeded so it is stable across loads
  return { vec: FEATS.map(() => Math.round(r() * 10) / 10), known: false };
}

const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const matMul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const T = (A) => A[0].map((_, j) => A.map(r => r[j]));
const softmax = (z) => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };

function attend(tokens, { scale = true, causal = false } = {}) {
  const emb = tokens.map(embed), X = emb.map(e => e.vec);
  const Q = matMul(X, WQ), K = matMul(X, WK), V = matMul(X, WV);
  const raw = Q.map(q => K.map(k => dot(q, k)));                        // S_raw[i][j] = q_i · k_j
  const div = scale ? Math.sqrt(DK) : 1;
  const scaled = raw.map(r => r.map(v => v / div));
  const masked = scaled.map((r, i) => r.map((v, j) => (causal && j > i ? -Infinity : v)));
  const A = masked.map(softmax);                                         // row-wise softmax; e^-inf = 0
  const Z = matMul(A, V);                                                // z_i = Σ_j a_ij v_j
  return { tokens, known: emb.map(e => e.known), X, Q, K, V, raw, scaled, masked, A, Z, div };
}

// Single source of truth for the lab, the stepper and the live math.
const TOKENS = ['the', 'cat', 'sat', 'on', 'the', 'mat'];
const state = { query: 2, scale: true, causal: false, view: 'weights', sim: null };
const recompute = () => { state.sim = attend(TOKENS, state); };
recompute();

/* ---------- helpers ---------- */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function f(v, d = 2) {
  if (v === -Infinity) return '−∞';
  if (!isFinite(v)) return '—';
  const r = Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v;
  return r.toFixed(d).replace('-', '−');
}
const vec = (v, d = 2) => '[' + v.map(x => f(x, d)).join(', ') + ']';
const SUB = '₀₁₂₃₄₅₆₇₈₉';
const lbl = (i, toks = TOKENS) => toks[i] + (toks.filter(t => t === toks[i]).length > 1 ? String(i + 1).replace(/\d/g, d => SUB[d]) : '');
const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);

/* ---------- 2. Main stage renderer (SVG) ---------- */
const svg = $('stage-svg'), stageEl = $('stage');
let shown = null, tweenId = 0;          // displayed per-key weights (tweened toward the selected row)

function drawStage() {
  const { sim, query } = state, n = TOKENS.length;
  const W = stageEl.clientWidth, H = stageEl.clientHeight;
  if (!W || !H) return;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const wide = W >= 640;
  const arc = wide ? { x: 16, y: 56, w: W * 0.54 - 16, h: H - 76 } : { x: 10, y: 56, w: W - 20, h: H * 0.52 - 56 };
  const hm = wide ? { x: W * 0.58, y: 56, w: W * 0.42 - 20, h: H - 76 } : { x: 10, y: H * 0.585, w: W - 20, h: H * 0.415 - 30 };
  const weights = shown || sim.A[query];
  let s = '';

  // --- Arc view: queries on top, keys/values on the bottom ---
  const slot = arc.w / n, chipW = Math.min(64, slot - 6), chipH = 28;
  const topY = arc.y + 22, botY = arc.y + arc.h - chipH - 4;
  const cx = (i) => arc.x + slot * (i + 0.5);
  s += `<text x="${arc.x + arc.w / 2}" y="${topY - 8}" text-anchor="middle" font-size="12" style="fill:var(--text-3)">queries: what each word is looking for</text>`;
  s += `<text x="${arc.x + arc.w / 2}" y="${botY + chipH + 16}" text-anchor="middle" font-size="12" style="fill:var(--text-3)">keys · values</text>`;
  const wMax = Math.max(...weights);
  for (let j = 0; j < n; j++) {               // lines first so chips sit on top
    const masked = sim.masked[query][j] === -Infinity, w = weights[j];
    const x1 = cx(query), y1 = topY + chipH, x2 = cx(j), y2 = botY, my = (y1 + y2) / 2;
    const d = `M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}`;
    if (masked) s += `<path d="${d}" fill="none" stroke-dasharray="4 5" style="stroke:var(--text-3)" stroke-width="1.2" opacity=".6"/>`;
    else s += `<path d="${d}" fill="none" style="stroke:var(--c-hidden)" stroke-width="${(1 + 14 * w).toFixed(2)}" stroke-linecap="round" opacity="${(0.25 + 0.75 * w / wMax).toFixed(3)}"/>`;
  }
  for (let i = 0; i < n; i++) {
    const sel = i === query;
    s += `<g class="chip-q" data-q="${i}" data-tip="<b>${esc(TOKENS[i])}</b> query q = ${vec(sim.Q[i])}<br>click to select">
      <rect x="${cx(i) - chipW / 2}" y="${topY}" width="${chipW}" height="${chipH}" rx="8" style="fill:${sel ? 'var(--c-input)' : 'var(--surface-solid)'};stroke:var(--c-input)" stroke-width="1.5"/>
      <text x="${cx(i)}" y="${topY + 18.5}" text-anchor="middle" font-size="13" font-weight="600" style="fill:${sel ? 'var(--bg)' : 'var(--text)'}">${esc(TOKENS[i])}</text></g>`;
  }
  for (let j = 0; j < n; j++) {
    const masked = sim.masked[query][j] === -Infinity, w = weights[j];
    const tipTxt = masked ? `<b>${esc(TOKENS[j])}</b> is in the future of <b>${esc(TOKENS[query])}</b>: score set to −∞, weight 0`
      : `<b>${esc(TOKENS[query])} → ${esc(TOKENS[j])}</b><br>k = ${vec(sim.K[j])}, v = ${vec(sim.V[j])}<br>weight a = ${f(sim.A[query][j], 3)}`;
    s += `<g data-tip="${esc(tipTxt)}">
      <rect x="${cx(j) - chipW / 2}" y="${botY}" width="${chipW}" height="${chipH}" rx="8" style="fill:var(--surface-solid);stroke:var(--c-weight)" stroke-width="1.5"/>
      <rect x="${cx(j) - chipW / 2}" y="${botY}" width="${chipW}" height="${chipH}" rx="8" style="fill:var(--c-hidden)" opacity="${masked ? 0 : (0.55 * w).toFixed(3)}"/>
      <text x="${cx(j)}" y="${botY + 18.5}" text-anchor="middle" font-size="13" font-weight="600" style="fill:${masked ? 'var(--text-3)' : 'var(--text)'}">${esc(TOKENS[j])}</text>
      <rect x="${cx(j) - 18}" y="${botY - 22}" width="36" height="17" rx="5" style="fill:var(--surface-solid)" opacity=".88"/>
      <text x="${cx(j)}" y="${botY - 9}" text-anchor="middle" font-size="12" font-weight="600" style="fill:${masked ? 'var(--text-3)' : 'var(--c-hidden)'}">${masked ? '0' : Math.round(w * 100) + '%'}</text></g>`;
  }

  // --- Heatmap of the full matrix ---
  const M = state.view === 'weights' ? sim.A : state.view === 'raw' ? sim.raw : sim.masked;
  const title = state.view === 'weights' ? 'A = softmax(rows)' : state.view === 'raw' ? 'raw scores QKᵀ' : `scores ÷ ${f(sim.div, 3)}` + (state.causal ? ' + mask' : '');
  const labW = 44, labH = 34;
  const cell = Math.max(18, Math.min((hm.w - labW) / n, (hm.h - labH - 18) / n));
  const gx = hm.x + labW, gy = hm.y + labH + 8;
  s += `<text x="${gx}" y="${hm.y + 2}" font-size="12" font-weight="600" style="fill:var(--text-2)">${title}</text>`;
  s += `<text x="${gx}" y="${hm.y + 18}" font-size="12" style="fill:var(--text-3)">row = query, column = key</text>`;
  const finite = M.flat().filter(isFinite), mMax = Math.max(1e-9, ...finite.map(Math.abs));
  for (let j = 0; j < n; j++) s += `<text x="${gx + cell * (j + 0.5)}" y="${gy - 6}" text-anchor="middle" font-size="12" style="fill:var(--text-2)">${esc(TOKENS[j])}</text>`;
  for (let i = 0; i < n; i++) {
    s += `<text class="chip-q" data-q="${i}" x="${gx - 6}" y="${gy + cell * (i + 0.5) + 4}" text-anchor="end" font-size="12" font-weight="${i === query ? 700 : 400}" style="fill:${i === query ? 'var(--c-input)' : 'var(--text-2)'}">${esc(TOKENS[i])}</text>`;
    for (let j = 0; j < n; j++) {
      const v = M[i][j], isMask = v === -Infinity;
      const color = state.view === 'weights' ? 'var(--c-hidden)' : v >= 0 ? 'var(--c-pos)' : 'var(--c-neg)';
      const op = isMask ? 0 : state.view === 'weights' ? v : Math.abs(v) / mMax;
      const tipTxt = `<b>${esc(TOKENS[i])} → ${esc(TOKENS[j])}</b><br>q·k = ${vec(sim.Q[i], 1)}·${vec(sim.K[j], 1)} = ${f(sim.raw[i][j])}<br>` +
        (isMask ? 'masked: −∞ → weight 0' : `÷ ${f(sim.div, 3)} = ${f(sim.scaled[i][j])}<br>softmax → a = ${f(sim.A[i][j], 3)}`);
      s += `<g class="chip-q" data-q="${i}" data-tip="${esc(tipTxt)}"><rect x="${gx + cell * j + 1}" y="${gy + cell * i + 1}" width="${cell - 2}" height="${cell - 2}" rx="4" style="fill:var(--surface-2);stroke:var(--border)"/>` +
        `<rect x="${gx + cell * j + 1}" y="${gy + cell * i + 1}" width="${cell - 2}" height="${cell - 2}" rx="4" style="fill:${color}" opacity="${(0.08 + 0.85 * op).toFixed(3)}" ${isMask ? 'visibility="hidden"' : ''}/>`;
      if (cell >= 34) s += `<text x="${gx + cell * (j + 0.5)}" y="${gy + cell * (i + 0.5) + 4}" text-anchor="middle" font-size="12" style="font-family:var(--mono);fill:${isMask ? 'var(--text-3)' : 'var(--text)'}">${isMask ? '−∞' : f(v)}</text>`;
      s += `</g>`;
    }
  }
  s += `<rect x="${gx - 2}" y="${gy + cell * query - 1}" width="${cell * n + 4}" height="${cell + 2}" rx="6" fill="none" style="stroke:var(--c-input)" stroke-width="2"/>`;
  svg.innerHTML = s;
}
new ResizeObserver(() => drawStage()).observe(stageEl);
svg.addEventListener('click', (e) => { const g = e.target.closest('[data-q]'); if (g) selectQuery(+g.dataset.q); });

function tweenTo(target) {
  const from = shown ? shown.slice() : target.slice(), id = ++tweenId, t0 = performance.now(), dur = MLViz.reduceMotion ? 0 : 450;
  function step(now) {
    if (id !== tweenId) return;
    const t = dur ? Math.min(1, (now - t0) / dur) : 1, e = 1 - Math.pow(1 - t, 3);
    shown = from.map((v, j) => v + (target[j] - v) * e);
    drawStage();
    if (t < 1) requestAnimationFrame(step); else shown = null;
  }
  requestAnimationFrame(step);
}

/* ---------- 3. Controls write state, then everything re-reads it ---------- */
const qSel = $('q-token');
qSel.innerHTML = TOKENS.map((t, i) => `<option value="${i}">${i + 1}. ${esc(t)}</option>`).join('');
qSel.value = String(state.query);

let lastRow = null;
function refresh(animate = true) {
  recompute();
  const row0 = state.sim.A[state.query];
  if (animate && lastRow && lastRow.length === row0.length) { shown = shown || lastRow; tweenTo(row0); } else { shown = null; tweenId++; drawStage(); }
  lastRow = row0.slice();
  const { sim, query } = state, row = sim.A[query], top = argmax(row);
  $('hud').innerHTML = `<span class="pill"><i class="swatch" style="background:var(--c-input)"></i>query: ${esc(TOKENS[query])}</span>` +
    `<span class="pill">${state.scale ? '÷ √3 = ÷ 1.732' : 'no scaling'}</span><span class="pill">mask: ${state.causal ? 'causal' : 'off'}</span>`;
  $('ro-q').textContent = vec(sim.Q[query], 1);
  $('ro-top').textContent = `${lbl(top)} (${f(row[top], 2)})`;
  $('ro-sum').textContent = f(row.reduce((a, b) => a + b, 0), 3);
  $('ro-z').textContent = vec(sim.Z[query]);
  updateLiveMath();
  if (stepper) stepper.go(stepper.index());   // keep the stepper showing the same state
}
function selectQuery(i) { state.query = Math.max(0, Math.min(TOKENS.length - 1, i | 0)); qSel.value = String(state.query); refresh(); }
qSel.addEventListener('change', () => selectQuery(+qSel.value));
$('scale').addEventListener('change', (e) => { state.scale = e.target.checked; refresh(); });
$('causal').addEventListener('change', (e) => { state.causal = e.target.checked; refresh(); });
$('view').addEventListener('change', (e) => { state.view = e.target.value; refresh(false); });

// Sweep: move the query along the sentence so you can see each row's pattern in turn.
let sweepTimer = null;
const sweepBtn = $('sweep');
function stopSweep() { clearInterval(sweepTimer); sweepTimer = null; sweepBtn.setAttribute('aria-pressed', 'false'); sweepBtn.textContent = '▶ Sweep queries'; }
sweepBtn.addEventListener('click', () => {
  if (sweepTimer) return stopSweep();
  sweepBtn.setAttribute('aria-pressed', 'true'); sweepBtn.textContent = '❚❚ Stop sweep';
  sweepTimer = setInterval(() => selectQuery((state.query + 1) % TOKENS.length), 1400);
});

/* ---------- Scaling demo: random q, k with N(0,1) entries ---------- */
const DKS = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512];
document.getElementById('dk').max = String(DKS.length - 1);
let seed = 7, demo = null;
function runDemo() {
  const dk = DKS[dkCtl.get()], r = rng(seed);
  const q = Array.from({ length: dk }, r.normal);
  const keys = Array.from({ length: 6 }, () => Array.from({ length: dk }, r.normal));
  const raw = keys.map(k => dot(q, k));
  const pu = softmax(raw), ps = softmax(raw.map(v => v / Math.sqrt(dk)));
  // empirical spread of q·k over many fresh pairs (fixed seed so the readout is stable)
  const r2 = rng(999), N = 1500; let s2 = 0;
  for (let t = 0; t < N; t++) { let d = 0; for (let c = 0; c < dk; c++) d += r2.normal() * r2.normal(); s2 += d * d; }
  demo = { dk, raw, pu, ps, std: Math.sqrt(s2 / N) };
  const slope = (p) => Math.max(...p.map(x => x * (1 - x)));
  $('ro-std').textContent = `${f(demo.std, 2)} (√d_k = ${f(Math.sqrt(dk), 2)})`;
  $('ro-maxu').textContent = f(Math.max(...pu), 3);
  $('ro-maxs').textContent = f(Math.max(...ps), 3);
  $('ro-gu').textContent = f(slope(pu), 3);
  $('ro-gs').textContent = f(slope(ps), 3);
  if (scaleCv) scaleCv.redraw();
}
const dkCtl = range('dk', { map: v => Math.round(v), format: v => String(DKS[Math.round(v)]), onInput: runDemo });
let scaleCv = null;
$('reroll').addEventListener('click', () => { seed = (seed * 31 + 11) % 100003; runDemo(); });
scaleCv = canvas($('scale-canvas'), (ctx, w, h) => {
  if (!demo) return;
  const pal = palette(), pad = 10, gap = 24, half = (w - 2 * pad - gap) / 2, top = 30, base = h - 26, ph = base - top;
  [['without scaling: softmax(q·k)', demo.pu, pal.loss], ['with scaling: softmax(q·k / √d_k)', demo.ps, pal.hidden]].forEach(([title, p, col], g) => {
    const x0 = pad + g * (half + gap), bw = half / 6;
    ctx.font = '600 12px Inter, system-ui'; ctx.fillStyle = pal.text2; ctx.textAlign = 'left';
    const t = ctx.measureText(title).width > half ? title.split(':')[0] : title;
    ctx.fillText(t, x0, 14);
    ctx.strokeStyle = pal.border; ctx.beginPath(); ctx.moveTo(x0, base + 0.5); ctx.lineTo(x0 + half, base + 0.5); ctx.stroke();
    const mi = argmax(p);
    p.forEach((v, j) => {
      const bh = Math.max(1, v * ph), x = x0 + j * bw + bw * 0.15, ww = bw * 0.7;
      ctx.fillStyle = col; ctx.globalAlpha = 0.35 + 0.65 * v; ctx.fillRect(x, base - bh, ww, bh); ctx.globalAlpha = 1;
      ctx.fillStyle = pal.text3; ctx.textAlign = 'center'; ctx.font = '12px Inter, system-ui';
      ctx.fillText('k' + (j + 1), x + ww / 2, base + 16);
      if (bw >= 34 || j === mi) { ctx.fillStyle = pal.text; ctx.font = '600 12px JetBrains Mono, monospace'; ctx.fillText(v.toFixed(2), x + ww / 2, Math.max(top - 2, base - bh - 5)); }
    });
  });
});
runDemo();

/* ---------- 4a. Step-by-step: DOM matrices that read the same state ---------- */
function mat(M, o = {}) {
  const rows = o.rows || M.map((_, i) => ''), cols = o.cols || M[0].map(() => '');
  const finite = M.flat().filter(isFinite), mx = Math.max(1e-9, ...finite.map(Math.abs));
  const color = o.color || 'var(--text-3)';
  let h = `<figure class="m"><figcaption>${o.title || ''} <small>${M.length}×${M[0].length}</small></figcaption><table class="mat"><tr><th></th>${cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr>`;
  M.forEach((r, i) => {
    h += `<tr class="${o.hiRow === i ? 'hi' : ''}"><th class="rl">${esc(rows[i])}</th>`;
    r.forEach((v, j) => {
      const masked = v === -Infinity, pct = masked ? 0 : Math.round(8 + 50 * Math.abs(v) / mx);
      const cls = [masked ? 'masked' : '', o.hiCell && o.hiCell[0] === i && o.hiCell[1] === j ? 'hc' : ''].join(' ');
      h += `<td class="${cls}" style="${masked ? '' : `background:color-mix(in srgb, ${color} ${pct}%, transparent)`}">${f(v, o.d ?? 2)}</td>`;
    });
    h += '</tr>';
  });
  return h + '</table></figure>';
}
const op = (s) => `<span class="op">${s}</span>`;
const rowLabels = () => TOKENS.map((_, i) => lbl(i));
const bars = (items) => `<div class="bars">${items.map(it => `<div class="b ${it.top ? 'top' : ''}"><span>${esc(it.label)}</span><div class="track"><div class="fill" style="width:${(100 * it.v).toFixed(1)}%"></div></div><span>${f(it.v, 3)}</span></div>`).join('')}</div>`;
const stepStage = $('step-stage');
function show(html) { stepStage.innerHTML = html; if (window.renderMathInElement) try { renderMathInElement(stepStage, { delimiters: [{ left: '$', right: '$', display: false }], throwOnError: false }); } catch (e) {} }

const S = () => state.sim, Qi = () => state.query, Qn = () => TOKENS[state.query];
const topKey = () => { const m = S().masked[Qi()]; return argmax(m.map((v, j) => (j === Qi() && m.filter(isFinite).length > 1 ? -Infinity : v))); }; // strongest *other* key when possible

const steps = [
  { title: '1 · Words become vectors',
    get text() { return `Each word is looked up in an embedding table. Our toy embeddings have $d_{model}=4$ readable features. "${Qn()}" is ${vec(S().X[Qi()], 1)}. Stacking the 6 rows gives $X$.`; },
    enter() { show(`<div class="eqrow">${mat(S().X, { title: 'X (embeddings)', rows: rowLabels(), cols: FEATS, hiRow: Qi(), d: 1 })}</div><p class="step-note">Real models learn embeddings with hundreds of dimensions that aren't individually readable. The mechanism is identical.</p>`); } },
  { title: '2 · Project into queries: Q = X W_Q',
    get text() { return `Multiply every row of $X$ by $W_Q$. Row "${Qn()}" becomes its query $q = ${vec(S().Q[Qi()], 1)}$: what this word is looking for (want-noun, want-verb, want-animate).`; },
    enter() { show(`<div class="eqrow">${mat(S().X, { title: 'X', rows: rowLabels(), cols: FEATS, hiRow: Qi(), d: 1 })}${op('×')}${mat(WQ, { title: 'W_Q', rows: FEATS, cols: QDIMS, d: 0 })}${op('=')}${mat(S().Q, { title: 'Q', rows: rowLabels(), cols: QDIMS, hiRow: Qi(), color: 'var(--c-input)', d: 1 })}</div>`); } },
  { title: '3 · Keys and values from the same X',
    get text() { return `Two more matrices give every word a key (what it advertises) and a value (what it hands over). Same input, different lens: $K = XW_K$, $V = XW_V$. In this toy, "the" gets an all-zero key and value and "on" nearly so: function words advertise and carry almost nothing.`; },
    enter() { show(`<div class="eqrow">${mat(WK, { title: 'W_K', rows: FEATS, cols: KDIMS, d: 0 })}${op('→')}${mat(S().K, { title: 'K = X W_K', rows: rowLabels(), cols: KDIMS, color: 'var(--c-weight)', d: 1 })}</div><div class="eqrow">${mat(WV, { title: 'W_V', rows: FEATS, cols: VDIMS, d: 0 })}${op('→')}${mat(S().V, { title: 'V = X W_V', rows: rowLabels(), cols: VDIMS, color: 'var(--c-output)', d: 1 })}</div>`); } },
  { title: '4 · Score every pair: Q Kᵀ',
    get text() { const s = S(), i = Qi(), j = topKey(); return `Entry $(i,j)$ is the dot product $q_i\\cdot k_j$. For "${Qn()}" and "${TOKENS[j]}": ${s.Q[i].map((v, c) => `${f(v, 1)}×${f(s.K[j][c], 1)}`).join(' + ')} = <b>${f(s.raw[i][j])}</b>. A 6×3 times 3×6 gives a 6×6 table.`; },
    enter() { const s = S(); show(`<div class="eqrow">${mat(s.Q, { title: 'Q', rows: rowLabels(), cols: QDIMS, hiRow: Qi(), color: 'var(--c-input)', d: 1 })}${op('×')}${mat(T(s.K), { title: 'Kᵀ', rows: KDIMS, cols: rowLabels(), color: 'var(--c-weight)', d: 1 })}${op('=')}${mat(s.raw, { title: 'raw scores', rows: rowLabels(), cols: rowLabels(), hiRow: Qi(), hiCell: [Qi(), topKey()], color: 'var(--c-pos)' })}</div>`); } },
  { title: '5 · Scale by √d_k',
    get text() { const s = S(), i = Qi(), j = topKey(); return state.scale ? `Divide every score by $\\sqrt{d_k}=\\sqrt{3}=1.732$. ${f(s.raw[i][j])} becomes <b>${f(s.scaled[i][j])}</b>. With longer vectors the raw scores would be much larger; see the √d_k demo above.` : `Scaling is switched <b>off</b> in the lab, so the scores pass through unchanged (÷1). Tick "Divide scores by √d_k" to compare.`; },
    enter() { const s = S(), i = Qi(); show(`<div class="eqrow">${mat([s.raw[i]], { title: `raw row for "${Qn()}"`, rows: [lbl(i)], cols: rowLabels(), color: 'var(--c-pos)' })}${op('÷ ' + f(s.div, 3))}</div><div class="eqrow">${op('=')}${mat([s.scaled[i]], { title: 'scaled row', rows: [lbl(i)], cols: rowLabels(), color: 'var(--c-pos)' })}</div>`); } },
  { title: '6 · Mask (decoders only)',
    get text() { return state.causal ? `Causal mask is <b>on</b>: scores for words after "${Qn()}" are set to $-\\infty$, so the softmax will give them exactly 0. This is how GPT-style models avoid peeking at the future.` : `The mask is <b>off</b>, as in BERT-style encoders: every word may look at every other word. Tick "Causal mask" in the lab to see the upper triangle become $-\\infty$.`; },
    enter() { const s = S(); show(`<div class="eqrow">${mat(s.masked, { title: state.causal ? 'scaled scores + causal mask' : 'scaled scores (no mask)', rows: rowLabels(), cols: rowLabels(), hiRow: Qi(), color: 'var(--c-pos)' })}</div>`); } },
  { title: '7 · Softmax each row',
    get text() { const s = S(), i = Qi(), j = argmax(s.A[i]); const ex = s.masked[i].map(v => Math.exp(v)), sum = ex.reduce((a, b) => a + b, 0); return `Exponentiate the row and divide by its sum (${f(sum, 2)}). Every weight is positive and they add up to <b>${f(s.A[i].reduce((a, b) => a + b, 0), 3)}</b>. "${Qn()}" puts ${f(s.A[i][j], 2)} on "${TOKENS[j]}" (${f(ex[j], 2)} / ${f(sum, 2)}).`; },
    enter() { const s = S(), i = Qi(), ex = s.masked[i].map(v => Math.exp(v)); const top = argmax(s.A[i]); show(`<div class="eqrow">${mat([s.masked[i], ex, s.A[i]], { title: `row "${Qn()}"`, rows: ['s', 'eˢ', 'a = eˢ/Σ'], cols: rowLabels(), color: 'var(--c-hidden)' })}</div>${bars(s.A[i].map((v, j) => ({ label: lbl(j), v, top: j === top })))}`); } },
  { title: '8 · Blend the values',
    get text() { const s = S(), i = Qi(); return `The output for "${Qn()}" is $z = \\sum_j a_j v_j = ${vec(s.Z[i])}$. Its "alive" component comes from attending to animate nouns: "${Qn()}" now carries information it borrowed from its neighbours.`; },
    enter() { const s = S(), i = Qi(); const contrib = s.V.map((v, j) => v.map(x => x * s.A[i][j])); show(`<div class="eqrow">${mat(s.A[i].map(a => [a]), { title: 'a', rows: rowLabels(), cols: ['weight'], color: 'var(--c-hidden)' })}${op('⊙')}${mat(s.V, { title: 'V', rows: rowLabels(), cols: VDIMS, color: 'var(--c-output)', d: 1 })}${op('=')}${mat(contrib, { title: 'a_j · v_j', rows: rowLabels(), cols: VDIMS, color: 'var(--c-output)', d: 3 })}</div><div class="eqrow">${op('Σ rows =')}${mat([s.Z[i]], { title: `z for "${Qn()}"`, rows: [lbl(i)], cols: VDIMS, color: 'var(--c-output)', d: 3 })}</div>`); } },
  { title: '9 · All queries at once: Z = A V',
    get text() { return `Doing step 8 for every row at once is one matrix multiply: $Z = AV$. Each output row is a different mixture of the same values. A transformer then passes $Z$ on to the next part of the layer.`; },
    enter() { const s = S(); show(`<div class="eqrow">${mat(s.A, { title: 'A', rows: rowLabels(), cols: rowLabels(), hiRow: Qi(), color: 'var(--c-hidden)' })}${op('×')}${mat(s.V, { title: 'V', rows: rowLabels(), cols: VDIMS, color: 'var(--c-output)', d: 1 })}${op('=')}${mat(s.Z, { title: 'Z', rows: rowLabels(), cols: VDIMS, hiRow: Qi(), color: 'var(--c-output)' })}</div>`); } },
];
let stepper = null;
stepper = new Stepper($('stepper'), steps, { interval: 3200 });

/* ---------- Math section with live numbers ---------- */
function updateLiveMath() {
  const s = state.sim, i = state.query, j = argmax(s.A[i]);
  $('live-math-intro').textContent = `Selected query: "${TOKENS[i]}". Its strongest key is "${TOKENS[j]}" (position ${j + 1}).`;
  const q = s.Q[i].map(v => f(v, 1)).join(',\\,'), k = s.K[j].map(v => f(v, 1)).join(',\\,');
  tex($('live-s'), `\\begin{aligned} s_{${i + 1},${j + 1}} &= \\frac{q_{${i + 1}}\\cdot k_{${j + 1}}}{${state.scale ? '\\sqrt{3}' : '1'}} = \\frac{[${q}]\\cdot[${k}]}{${f(s.div, 3)}} \\\\ &= \\frac{${f(s.raw[i][j])}}{${f(s.div, 3)}} = ${f(s.scaled[i][j])} \\end{aligned}`, true);
  const sum = s.masked[i].reduce((a, v) => a + Math.exp(v), 0);
  tex($('live-a'), `a_{${i + 1},${j + 1}} = \\frac{e^{${f(s.scaled[i][j])}}}{\\sum_l e^{s_{${i + 1},l}}} = \\frac{${f(Math.exp(s.scaled[i][j]))}}{${f(sum)}} = ${f(s.A[i][j], 3)}`, true);
  tex($('live-z'), `z_{${i + 1}} = \\sum_j a_{${i + 1},j}\\,v_j = [${s.Z[i].map(v => f(v, 3)).join(',\\,')}]`, true);
}

/* ---------- 4b. Try it: user's own sentence ---------- */
const sentEl = $('sentence'), tryQ = $('try-q');
let trySim = null, tryTimer = 0;
function parseSentence(str) {
  return String(str).toLowerCase().replace(/[^a-z' ]+/g, ' ').split(/\s+/).filter(Boolean).slice(0, 8);
}
function runTry(keepQuery) {
  const toks = parseSentence(sentEl.value);
  if (!toks.length) { trySim = null; $('try-msg').textContent = 'Type at least one word.'; $('try-bars').innerHTML = ''; $('try-heat').innerHTML = ''; $('try-summary').textContent = ''; tryQ.innerHTML = ''; return; }
  const prevQ = +tryQ.value;
  trySim = attend(toks, { scale: true, causal: false });
  tryQ.innerHTML = toks.map((t, i) => `<option value="${i}">${i + 1}. ${esc(t)}</option>`).join('');
  const qi = keepQuery && prevQ < toks.length ? prevQ : Math.min(2, toks.length - 1);
  tryQ.value = String(qi);
  const unknown = toks.filter((_, i) => !trySim.known[i]);
  const extra = parseSentence(sentEl.value).length < String(sentEl.value).trim().split(/\s+/).filter(Boolean).length ? ' Only the first 8 words are used.' : '';
  $('try-msg').innerHTML = (unknown.length ? `Not in the toy vocabulary (random embedding): <span class="unk">${unknown.map(esc).join(', ')}</span>.` : 'All words are in the toy vocabulary.') + extra;
  drawTry();
}
function drawTry() {
  if (!trySim) return;
  const { tokens: toks, A, known } = trySim, qi = Math.max(0, Math.min(toks.length - 1, +tryQ.value || 0));
  const lab = toks.map((_, i) => lbl(i, toks));
  const top = argmax(A[qi]);
  $('try-bars').innerHTML = `<div class="sec-num">how "${esc(toks[qi])}" splits its attention</div>` + bars(A[qi].map((v, j) => ({ label: lab[j], v, top: j === top })));
  let h = mat(A, { title: 'A', rows: lab, cols: lab, hiRow: qi, color: 'var(--c-hidden)' });
  $('try-heat').innerHTML = h;
  $('try-heat').querySelectorAll('th').forEach(th => { const k = lab.indexOf(th.textContent); if (k >= 0 && !known[k]) th.classList.add('unk'); });
  const strongest = A.map((r, i) => `${toks[i]} → ${toks[argmax(r)]}`).join(', ');
  const dup = toks.some((t, i) => toks.indexOf(t) !== i);
  $('try-summary').textContent = `Strongest link per word: ${strongest}.` + (dup ? ' Repeated words have identical rows: without positional encodings, attention cannot tell them apart.' : '');
}
sentEl.addEventListener('input', () => { clearTimeout(tryTimer); tryTimer = setTimeout(() => runTry(false), 120); });
tryQ.addEventListener('change', drawTry);
$('ex-chips').addEventListener('click', (e) => { const b = e.target.closest('[data-s]'); if (b) { sentEl.value = b.dataset.s; runTry(false); } });
runTry(false);

/* ---------- Quiz ---------- */
quiz($('quiz-box'), [
  { q: 'A sentence has $n = 6$ tokens and $d_k = 3$. What is the shape of $QK^\\top$?',
    options: ['3 × 3', '6 × 3', '6 × 6', '3 × 6'], answer: 2,
    why: '$Q$ is 6×3 and $K^\\top$ is 3×6, so the product is 6×6: one score for every (query, key) pair. Its size grows with $n^2$, which is why long contexts are expensive.' },
  { q: 'Predict: in the lab, with query "sat" selected, you untick <em>Divide scores by √d_k</em>. What happens to the weight on "cat"?',
    options: ['It goes up (about 0.49 → 0.75)', 'It goes down (about 0.49 → 0.30)', 'It stays the same, scaling cancels in the softmax', 'It becomes exactly 1'], answer: 0,
    why: 'Dividing by $\\sqrt{3}$ shrinks the gaps between scores. Without it the gaps are bigger, and softmax exaggerates the biggest one: "cat" rises from 0.49 to 0.75. Try the checkbox and watch the line to "cat" thicken. Scaling does not cancel: softmax depends on differences between scores, and dividing changes those differences.' },
  { q: 'A row of already-scaled scores is $[2,\\ 0,\\ 0]$. What weight does softmax give the first key? (2 decimals)',
    numeric: 0.787, tolerance: 0.01,
    why: '$e^2 / (e^2 + e^0 + e^0) = 7.389 / 9.389 \\approx 0.787$. The other two each get $1/9.389 \\approx 0.106$, and the three add to 1.' },
  { q: 'With the causal mask on, what does the first token ("the") attend to?',
    options: ['Equally to all six tokens', 'Only to itself, with weight 1', 'Mostly to "cat", like without the mask', 'Nothing: its row is all zeros'], answer: 1,
    why: 'Every other position is in its future, so those scores become $-\\infty$ and get weight 0. The softmax still sums to 1, so all the weight lands on itself. Tick <em>Causal mask</em> and select "the" (position 1) to see it.' },
  { q: 'Why are the two "the" rows of the attention matrix identical in this lesson?',
    options: ['A bug in the softmax', 'Identical embeddings give identical queries, and nothing encodes position', 'Function words always attend uniformly', 'Because $W_Q = W_K$'], answer: 1,
    why: 'Self-attention by itself is order-blind: the same word produces the same $q$, so it gets the same scores against every key. Real transformers add positional encodings to $X$ so that "the" at position 1 and "the" at position 5 differ. (The causal mask also breaks the tie, because the two positions see different prefixes.)' },
]);

refresh(false);
onTheme(() => drawStage());
MLViz.ready();
