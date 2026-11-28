// Build venues.json from the explorer's venues.js. usage: node tools/prep.mjs <path to venues.js> <path to pano/index.json>
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const [src, idx] = process.argv.slice(2);
const tmp = path.join(os.tmpdir(), 'venues_tmp_' + process.pid + '.mjs');
fs.copyFileSync(src, tmp);
const m = await import(pathToFileURL(tmp).href);
fs.unlinkSync(tmp);
const ids = JSON.parse(fs.readFileSync(idx, 'utf8'));
const v = m.VENUES.filter((x) => ids.includes(x.id)).map((x) => ({ id: x.id, zh: x.zh, en: x.en, cat: x.cat, deck: x.deck, indoor: !!x.indoor }));
fs.writeFileSync('venues.json', JSON.stringify(v, null, 1));
console.log(v.length, [...new Set(v.map((x) => x.cat))].join(','));
console.log(JSON.stringify(v.find((x) => x.id === 'piazza')), JSON.stringify(v.find((x) => x.id === 'sanctuary')));
