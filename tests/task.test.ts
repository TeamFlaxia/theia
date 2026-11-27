import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { extractMeta, extractText, parseTaskRecord } from '../src/lib/adapters/crowd/task.ts';

describe('parseTaskRecord', () => {
  it('accepts a minimal done record', () => {
    const record = parseTaskRecord({ status: 'done', result: { output: 'hello' } });
    assert.equal(record.status, 'done');
  });

  it('rejects non-objects and unknown statuses', () => {
    assert.throws(() => parseTaskRecord(null));
    assert.throws(() => parseTaskRecord('done'));
    assert.throws(() => parseTaskRecord({ status: 'weird' }));
    assert.throws(() => parseTaskRecord({}));
  });

  it('rejects an oversized result', () => {
    const result = { output: 'x'.repeat(200_000) };
    assert.throws(() => parseTaskRecord({ status: 'done', result }));
  });

  it('keeps a bounded failed reason', () => {
    const record = parseTaskRecord({ status: 'failed', error: 'x'.repeat(1000) });
    assert.equal(record.error?.length, 200);
  });
});

describe('extractText', () => {
  it('prefers output over text and joins string tokens', () => {
    assert.equal(extractText({ output: 'a', text: 'b' }), 'a');
    assert.equal(extractText({ tokens: ['a', 'b'] }), 'ab');
  });

  it('caps long text and never leaks unstructured upstream fields', () => {
    const result = { text: 'x'.repeat(100_000) };
    assert.ok(extractText(result).length <= 64_000);
    const cyclic: Record<string, unknown> = {};
    cyclic.self = cyclic;
    assert.equal(extractText(cyclic), '');
    assert.equal(extractText({ output: 42, internal: { host: '10.0.0.5' } }), '');
  });

  it('extracts a string result but caps it', () => {
    assert.equal(extractText('hi'), 'hi');
    assert.ok(extractText('x'.repeat(100_000)).length <= 64_000);
  });
});

describe('extractMeta', () => {
  it('uses only allowlisted fields and never spreads untrusted objects', () => {
    const meta = extractMeta(
      {
        engine: 'demo',
        paths: 999,
        nodes: [{ id: 'x', label: 'y', weight: 2, confidence: 3, status: 'bogus', latencyMs: -1 }],
        merge: { rule: 'bogus', temperature: -1, strength: 999, steps: 'bad' },
        __proto__: { polluted: true },
        extra: 'ignored',
      },
      'theia-dllm',
    );
    assert.equal(meta.engine, 'crowd');
    assert.equal(meta.model, 'theia-dllm');
    assert.ok(meta.paths >= 1 && meta.paths <= 64);
    assert.ok(meta.nodes.every((node) => node.confidence >= 0 && node.confidence <= 1));
    assert.ok(
      meta.nodes.every((node) =>
        ['idle', 'denoising', 'committed', 'dropped'].includes(node.status),
      ),
    );
    assert.ok(Array.isArray(meta.merge.steps));
    assert.match(meta.merge.rule, /^(confidence-count|logit-mean|probability-mean|poe)$/);
    assert.equal('extra' in meta, false);
    assert.equal(({} as any).polluted, undefined);
  });

  it('deduplicates node ids so keyed UI lists cannot crash', () => {
    const meta = extractMeta({ nodes: [{ id: 'dup' }, { id: 'dup' }, { id: 'dup' }] }, 'm');
    assert.equal(new Set(meta.nodes.map((node) => node.id)).size, meta.nodes.length);
  });

  it('terminates on duplicate 64-character node ids', { timeout: 500 }, () => {
    const id = 'a'.repeat(64);
    const meta = extractMeta({ nodes: [{ id }, { id }] }, 'm');
    assert.equal(meta.nodes.length, 2);
    assert.notEqual(meta.nodes[0].id, meta.nodes[1].id);
  });

  it('reads SDK 0.8.0 result fields when result.swarm is absent', () => {
    const meta = extractMeta(
      { expertCount: 3, nodes: [{ nodeId: 'n1', confidence: 0.8 }], steps: 8, mergeRule: 'poe' },
      'm',
    );
    assert.equal(meta.paths, 3);
    assert.equal(meta.nodes[0].id, 'n1');
    assert.equal(meta.merge.rule, 'poe');
    assert.equal(meta.notice, undefined);
  });

  it('drops the fallback notice when real stats are provided', () => {
    const meta = extractMeta(
      {
        swarm: { paths: 2, nodes: [{ id: 'a', confidence: 0.9 }], merge: { steps: [{ step: 1 }] } },
      },
      'm',
    );
    assert.equal(meta.notice, undefined);
    assert.ok(Number.isInteger(meta.paths));
    assert.ok(meta.merge.steps.every((step) => Number.isInteger(step.step)));
  });

  it('produces a deterministic fallback notice when no stats are provided', () => {
    const meta = extractMeta(undefined, 'm');
    assert.equal(meta.engine, 'crowd');
    assert.match(meta.notice ?? '', /ensemble/i);
    assert.deepEqual(extractMeta(undefined, 'm'), meta);
  });
});
