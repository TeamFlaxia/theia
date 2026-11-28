/**
 * model-dev の仕様検証 CLI。
 *   npm run validate:spec
 *   node --experimental-strip-types model-dev/scripts/check.mjs model-dev/model.json --contract
 *   node --experimental-strip-types model-dev/scripts/check.mjs model-dev/model.json --artifact model-dev/artifact.json --verify-download
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import {
  GATE_DEFINITIONS,
  GATE_IDS,
  validateArtifact,
  validatePinned,
  validateSpec,
} from '../src/spec.ts';

function fail(message) {
  console.error(`[model-dev] ${message}`);
  process.exit(1);
}

const path = process.argv[2] ?? 'model-dev/model.json';
const args = process.argv.slice(3);
for (const flag of args.filter((arg) => arg.startsWith('--'))) {
  if (!['--contract', '--artifact', '--verify-download'].includes(flag))
    fail(`unknown flag: ${flag}`);
}
let parsed;
try {
  parsed = JSON.parse(readFileSync(path, 'utf8'));
} catch (error) {
  fail(`cannot read ${path}: ${error.message}`);
}

const result = validateSpec(parsed);
if (!result.ok) {
  for (const message of result.errors) fail(message);
}
console.log(`[model-dev] spec OK: ${result.value.id} (${result.value.conversion.quant})`);

// すべてのゲートに「何を検証するか」の定義が無ければ不合格。
for (const gate of GATE_IDS) {
  if (!GATE_DEFINITIONS[gate]) fail(`gate ${gate} has no definition`);
}
if (args.includes('--contract')) {
  for (const gate of GATE_IDS) console.log(`  ${gate}: ${GATE_DEFINITIONS[gate]}`);
  console.log(`[model-dev] ${GATE_IDS.length} gates defined`);
}

const artifactIndex = args.indexOf('--artifact');
if (artifactIndex >= 0) {
  const artifactPath = args[artifactIndex + 1];
  if (!artifactPath) fail('--artifact requires a path');
  let artifact;
  try {
    artifact = JSON.parse(readFileSync(artifactPath, 'utf8'));
  } catch (error) {
    fail(`cannot read ${artifactPath}: ${error.message}`);
  }
  const checked = validateArtifact(artifact);
  if (!checked.ok) {
    for (const message of checked.errors) fail(message);
  }
  const pinned = validatePinned(result.value, checked.value);
  if (!pinned.ok) {
    for (const message of pinned.errors) fail(message);
  }
  console.log(`[model-dev] artifact OK: ${checked.value.file}`);

  if (args.includes('--verify-download')) {
    const artifact = checked.value;
    const response = await fetch(artifact.url, { redirect: 'follow' });
    if (!response.ok) fail(`artifact download failed with HTTP ${response.status}`);
    const hash = createHash('sha256');
    let size = 0;
    for await (const chunk of response.body) {
      size += chunk.length;
      if (size > artifact.maxBytes) fail(`artifact download exceeds maxBytes`);
      hash.update(chunk);
    }
    const sha256 = hash.digest('hex');
    if (sha256 !== artifact.sha256) fail(`artifact SHA-256 mismatch: ${sha256}`);
    if (size > artifact.maxBytes) fail(`artifact byte size mismatch: ${size}`);
    console.log(
      `[model-dev] G0 OK: ${size} bytes, sha256 ${sha256} (real file from ${artifact.url})`,
    );
  }
}
