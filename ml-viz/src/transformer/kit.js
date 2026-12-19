/* Transformer series: STAGE KIT. Every matrix is a "tensor tile": a grid of lit pillars on a dark plate, one pillar per number.
   Height = the value (negative values hang below the plate), colour = what the tensor IS (one colour per role, fixed across
   the whole series), brightness = magnitude. Hover any pillar for its exact value, its tensor, its index and the tensor's shape.
   Shared by all episodes: edit ml-viz/src/transformer/kit.js, then run node ml-viz/src/transformer/sync-core.mjs.
   Needs: THREE, scene, camera, basic, setMatOp, makeArrow, v3 (stage block). Labels are created later by makeTileLabels()
   because the labels block comes after this one. */
const TC = { tok: '#58C4DD', pos: '#83C167', q: '#E07A5F', k: '#5CD0B3', v: '#c792ea', att: '#F4D345', out: '#FF9F43',
  mask: '#FC6255', ffn: '#f78c6c', white: '#ffffff' };
const BOXG = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
scene.add(new THREE.HemisphereLight(0xffffff, 0x1b2430, 0.55));      // pillars read as lit colour, not as dark boxes
const TILES = [];
const _c = new THREE.Color(), _w = new THREE.Color(0xffffff), _dk = new THREE.Color(0x1a2029), _m4 = new THREE.Matrix4();
const _q = new THREE.Quaternion(), _s = new THREE.Vector3(), _p = new THREE.Vector3();
class Tile {
  // o: { name, rows, cols, color, hs (height per unit value), vmax (value at full brightness), cell, rowLabels, colLabels,
  //      title (html), tip(r, c, v) → html, flat (true: heat tiles, height ∝ value ≥ 0) }
  constructor(o) {
    this.o = { cell: 0.56, gap: 0.08, hs: 0.45, vmax: 2, ...o };
    const R = this.R = o.rows, Cc = this.C = o.cols; this.pitch = this.o.cell + this.o.gap;
    this.group = new THREE.Group(); scene.add(this.group);
    this.mat = new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0.05, transparent: true });
    this.mesh = new THREE.InstancedMesh(BOXG, this.mat, R * Cc); this.mesh.userData.tile = this;
    this.mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(R * Cc * 3), 3);
    this.group.add(this.mesh);
    const w = Cc * this.pitch + 0.14, d = R * this.pitch + 0.14;
    this.plateMat = new THREE.MeshStandardMaterial({ color: 0x1a2330, roughness: 0.9, transparent: true, opacity: 0.92 }); this.plateBase = this.o.plateOp ?? 0.92;
    this.plate = new THREE.Mesh(new THREE.BoxGeometry(w, 0.05, d).translate(0, -0.03, 0), this.plateMat); this.group.add(this.plate);
    this.rimMat = new THREE.LineBasicMaterial({ color: new THREE.Color(this.o.color), transparent: true, opacity: 0.5 });
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(w, 0.05, d).translate(0, -0.03, 0)), this.rimMat);
    this.group.add(e);
    this.vals = Array.from({ length: R }, () => Array(Cc).fill(0));
    this.op = 0; this.labOp = 1; this.valOp = 0; this.rowOp = 1; this.labs = [];
    this.base = new THREE.Color(this.o.color);
    TILES.push(this);
  }
  cx(c) { return (c - (this.C - 1) / 2) * this.pitch; }
  cz(r) { return (r - (this.R - 1) / 2) * this.pitch; }
  // world position of a cell (top of its pillar if top = true)
  at(r, c, top = true) { const v = this.vals[r]?.[c] ?? 0, h = top ? Math.max(0, v * this.o.hs) + 0.12 : 0;
    _p.set(this.cx(c), h, this.cz(r)); return this.group.localToWorld(_p.clone()); }
  edge(side, off = 0.45) {   // a point just off one edge, for titles: 'back' | 'front' | 'left' | 'right'
    const hw = this.C * this.pitch / 2, hd = this.R * this.pitch / 2;
    const p = { back: [0, 0.05, -hd - off], front: [0, 0.05, hd + off], left: [-hw - off, 0.05, 0], right: [hw + off, 0.05, 0] }[side];
    return this.group.localToWorld(new THREE.Vector3(...p));
  }
  // vals: R×C numbers (±Infinity allowed: −∞ draws as a red sunken chip). o: { op, hi(r,c) 0..1, dim(r,c) 0..1 (1 = full),
  //   show(r,c) 0..1 (grow from nothing), color(r,c,v) → css colour | null, base(r,c) → y offset (stacking) }
  set(vals, op = 1, o = {}) {
    this.op = op; const vis = op > 0.005;
    this.group.visible = vis; if (!vis) return;
    setMatOp(this.mat, op); setMatOp(this.plateMat, op, this.plateBase); this.plateMat.depthWrite = this.plateBase > 0.9; setMatOp(this.rimMat, op, 0.5);
    this.mat.depthWrite = op > 0.97;
    const { cell, hs, vmax, flat } = this.o, wdt = cell * 0.86;
    for (let r = 0; r < this.R; r++) for (let c = 0; c < this.C; c++) {
      const i = r * this.C + c, v = vals[r]?.[c] ?? 0; this.vals[r][c] = v;
      const show = o.show ? clamp(o.show(r, c), 0, 1) : 1;
      let h, y;
      if (!Number.isFinite(v)) { h = 0.04; y = -0.09; }
      else { const hv = v * hs; h = Math.max(Math.abs(hv), 0.025) * show; y = hv < 0 ? -h : 0; }
      if (o.base) y += o.base(r, c);                       // stacking: this pillar starts on top of another one
      _s.set(wdt * (0.25 + 0.75 * show), h, wdt * (0.25 + 0.75 * show)); _p.set(this.cx(c), y, this.cz(r));
      _m4.compose(_p, _q, show < 0.01 ? _s.set(1e-4, 1e-4, 1e-4) : _s); this.mesh.setMatrixAt(i, _m4);
      const cc = o.color && o.color(r, c, v);
      if (!Number.isFinite(v)) _c.set(TC.mask);
      else if (cc) _c.set(cc);
      else { const m = clamp(Math.abs(v) / vmax, 0, 1); _c.copy(this.base).lerp(_dk, Math.min(0.85, 0.62 * (1 - m) ** 2 + (v < 0 && !flat ? 0.12 : 0))); }   // zeros read as empty
      if (o.hi) { const k = clamp(o.hi(r, c), 0, 1); if (k > 0) _c.lerp(_w, 0.32 * k); }
      if (o.dim) { const k = clamp(o.dim(r, c), 0, 1); _c.lerp(_dk, 1 - k); }
      this.mesh.setColorAt(i, _c);
    }
    this.mesh.instanceMatrix.needsUpdate = true; this.mesh.instanceColor.needsUpdate = true;
    this.mesh.computeBoundingSphere();
  }
  place(x, y, z, s = 1) { this.group.position.set(x, y, z); this.group.scale.setScalar(s); return this; }
  tipAt(r, c) {
    const v = this.vals[r][c], rl = this.o.rowLabels ? this.o.rowLabels[r] : r, cl = this.o.colLabels ? this.o.colLabels[c] : c;
    if (this.o.tip) return this.o.tip(r, c, v);
    return `<b style="color:${this.o.color}">${this.o.name}</b> [${rl}, ${cl}] = <b>${Number.isFinite(v) ? fmt(v, 3) : '−∞'}</b>` +
      `<br><span style="color:var(--dim)">shape ${this.R}×${this.C}${this.o.shapeNote ? ' · ' + this.o.shapeNote : ''}</span>`;
  }
}
// labels for every tile: title (above the back edge), row labels (left edge), optional value labels on the pillars
function makeTileLabels() {
  for (const t of TILES) {
    const th = v => clamp((v - 0.3) / 0.7, 0, 1);
    if (t.o.title) t.labs.push(addLabel(t.o.title, 'tag', () => t.edge(t.o.titleSide || 'back', t.o.titleOff ?? 0.5).add(new THREE.Vector3(0, t.o.titleLift ?? 0.35, 0)), () => th(t.op * t.labOp)));
    t.rowLabs = [];
    if (t.o.rowLabels) t.o.rowLabels.forEach((s, r) => { const L = addLabel(s, '', () => {
      const p = t.group.localToWorld(new THREE.Vector3(-t.C * t.pitch / 2 - 0.42, 0.05, t.cz(r))); return p; }, () => th(t.op * t.labOp * t.rowOp)); t.labs.push(L); t.rowLabs.push(L); });
    if (t.o.colLabels && t.o.showCols) t.o.colLabels.forEach((s, c) => t.labs.push(addLabel(s, '', () =>
      t.group.localToWorld(new THREE.Vector3(t.cx(c), 0.05, -t.R * t.pitch / 2 - 0.3)), () => th(t.op * t.labOp))));
    if (t.o.values) {
      t.vlab = [];
      for (let r = 0; r < t.R; r++) for (let c = 0; c < t.C; c++) {
        const L = addLabel('', 'val', () => t.at(r, c), () => th(t.op * t.valOp * (t.valMask ? t.valMask(r, c) : 1)));
        L.r = r; L.c = c; t.vlab.push(L);
      }
    }
  }
}
// change a row label's text (only touches the DOM when it changes)
function setRowLabel(t, r, html) { const L = t.rowLabs && t.rowLabs[r]; if (L && L.el.innerHTML !== html) L.el.innerHTML = html; }
// refresh value-label text (call after set) — only touches the DOM when the text changes
function tileValues(t, d = 2) {
  if (!t.vlab || t.valOp < 0.01) return;
  for (const L of t.vlab) { const v = t.vals[L.r][L.c], s = Number.isFinite(v) ? fmt(v, d) : '−∞'; if (L.el.textContent !== s) L.el.textContent = s; }
}
// hover: the pillar under the pointer, from any visible tile
function pickTile(e) {
  pick(e);
  const ms = TILES.filter(t => t.group.visible && t.op > 0.3).map(t => t.mesh);
  const hit = ray.intersectObjects(ms, false)[0];
  if (!hit) return null;
  const t = hit.object.userData.tile, r = Math.floor(hit.instanceId / t.C), c = hit.instanceId % t.C;
  return { t, r, c };
}
// a soft floor so tiles sit in a space, not in a void
const floorGrid = (() => {
  const pts = []; for (let i = -24; i <= 24; i += 1) pts.push(i, -0.08, -24, i, -0.08, 24, -24, -0.08, i, 24, -0.08, i);
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  const m = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x1c222b, transparent: true, opacity: 0.6 })); scene.add(m); return m;
})();
// thick flow arrows between tiles (data moving from one tensor to the next)
function flowArrow(color, r = 0.04) { const a = makeArrow(new THREE.Color(color).getHex(), r); a.mat.depthTest = false; a.group.children.forEach(c => c.renderOrder = 8); scene.add(a.group); return a; }
// portrait phones: the same shot from further back (the wide bench doesn't fit a tall screen otherwise)
function scriptedCam(S) { const c = { ...S.cam }; if (innerWidth < innerHeight) c.dist *= 1.0 + 1.0 * clamp(innerHeight / innerWidth - 1, 0, 1); return c; }
