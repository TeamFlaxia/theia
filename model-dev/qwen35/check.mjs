#!/usr/bin/env node
/**
 * Validate the Qwen3.5 zero-shot diffusion spec and artifact.
 *
 *   node --experimental-strip-types model-dev/qwen35/check.mjs
 *   node --experimental-strip-types model-dev/qwen35/check.mjs --verify-download
 *
 * Unlike model-dev/src/spec.ts (the legacy Qwen3-0.6B SFT pipeline), this is the
 * actual pinned artifact that Theia/Crowd serves.
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const here = new URL('.', import.meta.url);
const spec = JSON.parse(readFileSync(new URL('spec.json', here), 'utf8'));
const artifact = JSON.parse(readFileSync(new URL('artifact.json', here), 'utf8'));
const verify = process.argv.includes('--verify-download');
const errors = [];

const expect = (condition, message) => {
  if (!condition) errors.push(message);
};

expect(spec.id === artifact.modelId, 'artifact.modelId must equal spec.id');
expect(spec.source.repo === artifact.repo, 'artifact.repo must equal spec.source.repo');
expect(
  spec.source.revision === artifact.revision,
  'artifact.revision must equal spec.source.revision',
);
expect(spec.conversion.architecture === 'qwen3.5-dllm', 'architecture must be qwen3.5-dllm');
expect(spec.conversion.quant === artifact.quant, 'quant must match the artifact');
expect(spec.conversion.attentionKeyLength === 256, 'attentionKeyLength must be 256');
expect(spec.tokens.mask === 248077, 'mask token must be 248077');
expect(spec.tokens.imStart === 248045, 'imStart must be 248045');
expect(spec.tokens.imEnd === 248046, 'imEnd must be 248046');
expect(spec.architecture.blockCount === 24, 'blockCount must be 24');
expect(spec.architecture.linearAttentionLayers === 18, 'linear layers must be 18');
expect(spec.architecture.fullAttentionLayers === 6, 'full-attention layers must be 6');
expect(spec.runtime.blockSize === 32, 'blockSize must be 32');
expect(spec.runtime.contextTokens === 512, 'contextTokens must be 512');
expect(artifact.bytes <= spec.runtime.maxBytes, 'artifact exceeds runtime.maxBytes');
expect(
  artifact.url.includes(`/resolve/${artifact.revision}/${artifact.file}`),
  'artifact URL is not immutable',
);
expect(/^[0-9a-f]{64}$/.test(artifact.sha256), 'sha256 must be 64 lowercase hex');
if (errors.length) {
  for (const error of errors) console.error(`[qwen35] ${error}`);
  process.exit(1);
}

console.log(`[qwen35] spec OK: ${spec.id} (${spec.conversion.quant}, ${artifact.bytes} bytes)`);
console.log(
  `[qwen35] tokens mask=${spec.tokens.mask} imStart=${spec.tokens.imStart} imEnd=${spec.tokens.imEnd}`,
);
console.log(`[qwen35] layout 24 layers = 18 GDN + 6 full attention, block=32/context=512`);

if (verify) {
  const response = await fetch(artifact.url, { redirect: 'follow' });
  if (!response.ok) {
    console.error(`[qwen35] download failed: HTTP ${response.status}`);
    process.exit(1);
  }
  const hash = createHash('sha256');
  let size = 0;
  for await (const chunk of response.body) {
    size += chunk.length;
    if (size > spec.runtime.maxBytes) {
      console.error('[qwen35] download exceeds maxBytes');
      process.exit(1);
    }
    hash.update(chunk);
  }
  const sha256 = hash.digest('hex');
  if (sha256 !== artifact.sha256) {
    console.error(`[qwen35] SHA-256 mismatch: ${sha256}`);
    process.exit(1);
  }
  console.log(`[qwen35] G0 OK: ${size} bytes, ${sha256}`);
}
