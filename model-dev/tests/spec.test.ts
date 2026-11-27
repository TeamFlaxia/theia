import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  buildCommandPlan,
  GATE_IDS,
  ONE_GIB,
  validateArtifact,
  validatePinned,
  validateSpec,
} from '../src/spec.ts';

const specPath = fileURLToPath(new URL('../model.json', import.meta.url));
const valid = JSON.parse(readFileSync(specPath, 'utf8')) as unknown;

function clone(): Record<string, any> {
  return structuredClone(valid) as Record<string, any>;
}

describe('model-dev spec', () => {
  it('accepts the checked-in model.json', () => {
    const result = validateSpec(valid);
    assert.equal(result.ok, true, result.ok ? '' : result.errors.join(', '));
  });

  it('requires every gate exactly once (validator, not fixture)', () => {
    const duplicate = clone();
    duplicate.gates.push('G2');
    assert.equal(validateSpec(duplicate).ok, false);
    const missing = clone();
    missing.gates = missing.gates.filter((gate: string) => gate !== 'G2');
    assert.equal(validateSpec(missing).ok, false);
    const result = validateSpec(valid);
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.equal(result.value.gates.length, GATE_IDS.length);
    assert.equal(new Set(result.value.gates).size, GATE_IDS.length);
  });

  it('rejects a quant the converter cannot emit', () => {
    for (const quant of ['q4_1', 'q6_k', 'q5_0']) {
      const bad = clone();
      bad.conversion.quant = quant;
      assert.equal(validateSpec(bad).ok, false, `${quant} must fail`);
    }
  });

  it('rejects right_shift_logits=true (Tiny-A2D recipe)', () => {
    const bad = clone();
    bad.training.rightShiftLogits = true;
    assert.equal(validateSpec(bad).ok, false);
  });

  it('rejects a non-32 block size on training and runtime', () => {
    for (const path of ['training', 'runtime'] as const) {
      const bad = clone();
      bad[path].blockSize = 64;
      assert.equal(validateSpec(bad).ok, false);
    }
  });

  it('rejects a model larger than 1 GiB', () => {
    const bad = clone();
    bad.runtime.maxBytes = ONE_GIB + 1;
    assert.equal(validateSpec(bad).ok, false);
  });

  it('rejects unknown keys and dot-segment repos', () => {
    const typo = clone();
    typo.runtime.maxbyte = typo.runtime.maxBytes;
    delete typo.runtime.maxBytes;
    assert.equal(validateSpec(typo).ok, false);
    const dots = clone();
    dots.source.repo = 'owner/../repo';
    assert.equal(validateSpec(dots).ok, false);
  });

  it('rejects shell metacharacters in repo names', () => {
    const badRepo = clone();
    badRepo.source.repo = 'owner/repo;rm -rf /';
    assert.equal(validateSpec(badRepo).ok, false);
  });

  it('rejects wrong special token ids', () => {
    for (const [key, value] of [
      ['mask', 1],
      ['imStart', 2],
      ['imEnd', 3],
      ['bosPad', 4],
    ]) {
      const bad = clone();
      bad.tokens[key] = value;
      assert.equal(validateSpec(bad).ok, false, `${key} must be pinned`);
    }
  });

  it('rejects a missing attention.key_length', () => {
    const bad = clone();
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

  it('rejects a different host, repo, file or mutable ref', () => {
    assert.equal(
      validateArtifact({ ...artifact, url: artifact.url.replace('huggingface.co', 'evil.example') })
        .ok,
      false,
    );
    assert.equal(
      validateArtifact({ ...artifact, url: artifact.url.replace(artifact.revision, 'main') }).ok,
      false,
    );
    assert.equal(validateArtifact({ ...artifact, file: '../../etc/passwd.gguf' }).ok, false);
    assert.equal(
      validateArtifact({ ...artifact, sha256: artifact.sha256.toUpperCase() }).ok,
      false,
    );
    assert.equal(
      validateArtifact({
        ...artifact,
        url: artifact.url.replace('huggingface.co/', 'huggingface.co:8443/'),
      }).ok,
      false,
    );
    assert.equal(
      validateArtifact({ ...artifact, url: artifact.url.replace('https://', 'https://user:pass@') })
        .ok,
      false,
    );
  });

  it('detects spec/artifact drift', () => {
    const result = validateSpec(valid);
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.equal(validatePinned(result.value, artifact as never).ok, false);
    const aligned = {
      ...artifact,
      modelId: result.value.id,
      repo: result.value.source.repo,
      revision: result.value.source.revision,
    };
    assert.equal(validatePinned(result.value, aligned).ok, true);
  });

  it('allows dotted model ids used by existing pins', () => {
    assert.equal(validateArtifact({ ...artifact, modelId: 'qwen3-0.6b-diffusion-bd3lm' }).ok, true);
  });
});

describe('command plan', () => {
  it('wires SFT output into the GGUF conversion and pins the revision', () => {
    const result = validateSpec(valid);
    assert.equal(result.ok, true);
    if (!result.ok) return;
    const plan = buildCommandPlan(result.value);
    assert.deepEqual(
      plan.map((step) => step.id),
      ['convert-ar', 'sft', 'convert-gguf', 'pin-verify', 'verify-contract'],
    );
    assert.ok(plan[0].argv.includes(result.value.source.revision));
    assert.ok(plan[1].argv.at(-1)?.startsWith('.models/sft/'));
    assert.ok(plan[2].argv.includes(plan[1].argv.at(-1)!));
    assert.ok(plan[2].argv.includes('--quant'));
    assert.ok(plan.every((step) => step.cwd === '.'));
    assert.ok(plan.every((step) => step.gate.length > 0));
    assert.ok(plan.every((step) => !step.command.includes(';')));
  });
});
