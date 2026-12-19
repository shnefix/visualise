#!/usr/bin/env node
/* sync-core.mjs: refresh the shared regions of every Transformer-series episode.
     node ml-viz/src/transformer/sync-core.mjs [files…]      (default: every ml-viz/transformer-*.html except .offline)
   Regions:  /* @tf:model *​/ … /* @end:tf:model *​/   ← model.js with weights.json inlined
             /* @tf:kit *​/   … /* @end:tf:kit *​/     ← kit.js
   Like the engine's sync-engine.mjs: never edit these regions inside an episode. */
import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const HERE = dirname(fileURLToPath(import.meta.url)), VIZ = join(HERE, '..', '..');
const W = JSON.parse(readFileSync(join(HERE, 'weights.json'), 'utf8'));
const keep = ['vocab', 'pairs', 'config', 'weights', 'init_weights', 'init_loss', 'curve', 'curve_plain', 'curve_every', 'steps', 'final_loss', 'final_plain_ce', 'seed', 'weight_decay'];
const json = JSON.stringify(Object.fromEntries(keep.map(k => [k, W[k]])));
const model = readFileSync(join(HERE, 'model.js'), 'utf8').replace('__WEIGHTS__', json);
const kit = readFileSync(join(HERE, 'kit.js'), 'utf8');
const files = process.argv.slice(2).length ? process.argv.slice(2)
  : readdirSync(VIZ).filter(f => /^transformer-.*\.html$/.test(f) && !/\.offline\./.test(f)).map(f => join(VIZ, f));
for (const f of files) {
  let s = readFileSync(f, 'utf8'); const before = s;
  for (const [name, body] of [['model', model], ['kit', kit]]) {
    const re = new RegExp(`(/\\* @tf:${name} \\*/\\n)[\\s\\S]*?(/\\* @end:tf:${name} \\*/)`);
    if (!re.test(s)) { console.log(`  skip ${name} in ${f} (no region)`); continue; }
    s = s.replace(re, (_, a, b) => a + body.trimEnd() + '\n' + b);
  }
  if (s !== before) { writeFileSync(f, s); console.log('synced', f); } else console.log('up to date', f);
}
