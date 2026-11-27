import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  buildCommandPlan,
  GATE_IDS,
  ONE_GIB,
  validateArtifact,
  validateSpec,
} from '../src/spec.ts';

const specPath = fileURLToPath(new URL('../model.json', import.meta.url));
const valid = JSON.parse(readFileSync(specPath, 'utf8')) as unknown;

describe('model-dev spec', () => {
  it('accepts the checked-in model.json', () => {
    const result = validateSpec(valid);
    assert.equal(result.ok, true, result.ok ? '' : result.errors.join(', '));
  });

  it('contains every verification gate exactly once', () => {
    const result = validateSpec(valid);
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.deepEqual([...result.value.gates].sort(), [...GATE_IDS].sort());
  });

  it('rejects a quant without a decoding kernel', () => {
    const bad = structuredClone(valid) as Record<string, any>;
    bad.conversion.quant = 'q5_0';
    const result = validateSpec(bad);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.ok(result.errors.some((e) => e.includes('conversion.quant')));
  });

  it('rejects right_shift_logits=true (Tiny-A2D recipe)', () => {
    const bad = structuredClone(valid) as Record<string, any>;
    bad.training.rightShiftLogits = true;
    assert.equal(validateSpec(bad).ok, false);
  });

  it('rejects a non-32 block size on both training and runtime', () => {
    for (const path of ['training', 'runtime'] as const) {
      const bad = structuredClone(valid) as Record<string, any>;
      bad[path].blockSize = 64;
      assert.equal(validateSpec(bad).ok, false, `${path}.blockSize=64 must fail`);
    }
  });

  it('rejects a model larger than 1 GiB', () => {
    const bad = structuredClone(valid) as Record<string, any>;
    bad.runtime.maxBytes = ONE_GIB + 1;
    const result = validateSpec(bad);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.ok(result.errors.some((e) => e.includes('maxBytes')));
  });

  it('rejects a non-qwen3 tokenizer model', () => {
    const bad = structuredClone(valid) as Record<string, any>;
    bad.conversion.tokenizerModel = 'gpt2';
    assert.equal(validateSpec(bad).ok, false);
  });

  it('rejects missing gates', () => {
    const bad = structuredClone(valid) as Record<string, any>;
    bad.gates = bad.gates.filter((g: string) => g !== 'G2');
    const result = validateSpec(bad);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.ok(result.errors.some((e) => e.includes('G2')));
  });

  it('rejects a missing attention.key_length', () => {
    const bad = structuredClone(valid) as Record<string, any>;
    bad.conversion.attentionKeyLength = 64;
    assert.equal(validateSpec(bad).ok, false);
  });
});

describe('pinned artifact', () => {
  const artifact = {
    modelId: 'theia-dllm-06b',
    repo: 'example/theia-dllm-06b-GGUF',
    revision: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
    file: 'theia-dllm-06b-q4_0.gguf',
    url: 'https://huggingface.co/example/theia-dllm-06b-GGUF/resolve/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/theia-dllm-06b-q4_0.gguf',
    sha256: 'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc',
    maxBytes: 912680550,
  };

  it('accepts a fully pinned immutable artifact', () => {
    assert.equal(validateArtifact(artifact).ok, true);
  });

  it('rejects a mutable ref in the URL', () => {
    const bad = { ...artifact, url: artifact.url.replace(artifact.revision, 'main') };
    const result = validateArtifact(bad);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.ok(result.errors.some((e) => e.includes('immutable revision')));
  });

  it('rejects a short sha256', () => {
    assert.equal(validateArtifact({ ...artifact, sha256: 'abc' }).ok, false);
  });
});

describe('command plan', () => {
  it('emits the pipeline in conversion -> sft -> gguf -> verify order', () => {
    const result = validateSpec(valid);
    assert.equal(result.ok, true);
    if (!result.ok) return;
    const plan = buildCommandPlan(result.value);
    assert.deepEqual(
      plan.map((step) => step.id),
      ['convert-ar', 'sft', 'convert-gguf', 'verify-contract'],
    );
    assert.match(plan[2].command, /--quant q4_0/);
    assert.ok(plan.every((step) => step.gate.length > 0));
  });
});
