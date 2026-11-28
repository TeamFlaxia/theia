/**
 * Validate Theia LoRA expert pins (`model-dev/adapters.json`).
 *
 *   node model-dev/scripts/check-adapters.mjs
 *   node model-dev/scripts/check-adapters.mjs --verify-download
 *
 * The first form checks JSON shape, expert ids and immutable HF pin syntax.
 * `--verify-download` additionally fetches every artifact and compares the
 * real SHA-256 and byte count, which is the G0 check the base-artifact CLI
 * deliberately does not perform.
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { validateArtifact } from '../src/spec.ts';

const EXPERT_ID = /^[a-z0-9-]{1,51}$/;

function fail(message) {
  console.error(`[model-dev/adapters] ${message}`);
  process.exit(1);
}

const args = process.argv.slice(2);
const verify = args.includes('--verify-download');
for (const arg of args.filter((value) => value.startsWith('--'))) {
  if (arg !== '--verify-download') fail(`unknown flag: ${arg}`);
}
const path = args.find((value) => !value.startsWith('--')) ?? 'model-dev/adapters.json';

let document;
try {
  document = JSON.parse(readFileSync(path, 'utf8'));
} catch (error) {
  fail(`cannot read ${path}: ${error.message}`);
}
if (!document || typeof document !== 'object' || Array.isArray(document)) {
  fail('adapters.json must be an object');
}
if (typeof document.base !== 'string' || document.base.length === 0) {
  fail('base must name the base model spec');
}
if (
  !document.adapters ||
  typeof document.adapters !== 'object' ||
  Array.isArray(document.adapters)
) {
  fail('adapters must be an object keyed by expert id');
}

const ids = Object.keys(document.adapters);
if (ids.length === 0) fail('no adapters declared');
for (const id of ids) {
  if (!EXPERT_ID.test(id)) fail(`invalid expert id: ${id}`);
  const checked = validateArtifact(document.adapters[id]);
  if (!checked.ok) {
    for (const message of checked.errors) fail(`${id}: ${message}`);
  }
  const artifact = checked.value;
  if (artifact.modelId !== id) fail(`${id}: modelId must equal the expert id`);
  if (!artifact.file.includes(id)) fail(`${id}: file must include the expert id`);
  console.log(`[model-dev/adapters] ${id} OK: ${artifact.file} (${artifact.maxBytes} bytes)`);
}

if (verify) {
  for (const id of ids) {
    const artifact = document.adapters[id];
    const response = await fetch(artifact.url, { redirect: 'follow' });
    if (!response.ok) fail(`${id}: download failed with HTTP ${response.status}`);
    const hash = createHash('sha256');
    let size = 0;
    for await (const chunk of response.body) {
      size += chunk.length;
      if (size > artifact.maxBytes) fail(`${id}: download exceeds maxBytes`);
      hash.update(chunk);
    }
    const sha256 = hash.digest('hex');
    if (sha256 !== artifact.sha256) fail(`${id}: SHA-256 mismatch (${sha256})`);
    if (size > artifact.maxBytes) fail(`${id}: byte size mismatch (${size})`);
    console.log(`[model-dev/adapters] ${id} G0 OK: ${size} bytes, sha256 ${sha256}`);
  }
}

console.log(
  `[model-dev/adapters] ${ids.length} pin(s) validated${verify ? ' with real downloads' : ''}`,
);
