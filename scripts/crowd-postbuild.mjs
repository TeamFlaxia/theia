// adapter-static writes dist during/after Vite's closeBundle, so the versioned
// Crowd node bundle must be copied after `vite build` finishes. Mirrors the
// Flaxia host postbuild step: keep the built dist layout intact (relative
// imports and `new URL(..., import.meta.url)` for the worker and both WASM
// files), and drop only type/test leftovers.

import { cpSync, existsSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';

const crowdSrc = 'node_modules/@flaxia/node/dist';
if (!existsSync(crowdSrc)) throw new Error('@flaxia/node is not installed; run npm ci');

const { version } = JSON.parse(readFileSync(join(crowdSrc, '..', 'package.json'), 'utf8'));
const entry = readFileSync('src/lib/crowd-node.ts', 'utf8');
if (!entry.includes(`CROWD_NODE_VERSION = '${version}'`)) {
  throw new Error(`src/lib/crowd-node.ts must pin CROWD_NODE_VERSION = '${version}'`);
}

const dest = resolve('dist', `crowd/v${version}-0`);
rmSync(dest, { recursive: true, force: true });
cpSync(crowdSrc, dest, {
  recursive: true,
  filter: (src) =>
    !/(^|[\\/])__tests__([\\/]|$)/.test(src) &&
    !/\.d\.ts(\.map)?$/.test(src) &&
    !/\.map$/.test(src),
});

// Both WASM variants stay as individual assets next to index.js.
for (const wasm of ['friedflaxia_wasm_bg.wasm', 'friedflaxia_wasm_bg.scalar.wasm']) {
  const file = join(dest, wasm);
  if (!existsSync(file) || !statSync(file).isFile()) {
    throw new Error(`Crowd node asset missing: ${wasm}`);
  }
}
console.log(`Postbuild: copied Crowd node ${version} to dist/crowd/v${version}-0`);
