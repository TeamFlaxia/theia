import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  mergeProposals,
  normalizeScores,
  type PathProposal,
  softmax,
  staleWeight,
} from '../src/lib/core/merge.ts';

describe('softmax', () => {
  it('normalizes to a probability distribution', () => {
    const values = softmax([1, 2, 3]);
    assert.equal(values.length, 3);
    const sum = values.reduce((acc, value) => acc + value, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9);
    assert.ok(values[2] > values[1] && values[1] > values[0]);
  });

  it('handles an empty input', () => {
    assert.deepEqual(softmax([]), []);
  });
});

describe('staleWeight', () => {
  it('decays with age', () => {
    assert.equal(staleWeight(0, 0.5), 1);
    assert.equal(staleWeight(1, 0.5), 0.5);
    assert.equal(staleWeight(3, 0.5), 0.125);
  });

  it('never amplifies stale input', () => {
    assert.equal(staleWeight(2, 1.5), staleWeight(0, 1.5));
  });
});

describe('mergeProposals', () => {
  const shared: PathProposal[] = [
    { pathId: 'a', confidence: 0.9, logits: { A: 10, B: 0 } },
    { pathId: 'b', confidence: 0.9, logits: { A: 10, B: 0 } },
    { pathId: 'c', confidence: 0.6, logits: { B: 10, A: 0 } },
  ];

  it('returns nothing for an empty pool', () => {
    assert.deepEqual(mergeProposals([]), []);
  });

  it('probability-mean favors the majority token', () => {
    const merged = mergeProposals(shared, { rule: 'probability-mean' });
    assert.equal(merged[0].token, 'A');
  });

  it('confidence-count penalizes duplicated commitments', () => {
    const merged = mergeProposals(shared, {
      rule: 'confidence-count',
      strength: 64,
    });
    assert.equal(merged[0].token, 'B');
  });

  it('poe favors consensus', () => {
    const merged = mergeProposals(shared, { rule: 'poe' });
    assert.equal(merged[0].token, 'A');
  });

  it('logit-mean is available and deterministic', () => {
    const first = mergeProposals(shared, { rule: 'logit-mean' });
    const second = mergeProposals(shared, { rule: 'logit-mean' });
    assert.deepEqual(first, second);
    assert.equal(first[0].token, 'A');
  });

  it('down-weights stale proposals', () => {
    const fresh = mergeProposals(
      [
        { pathId: 'fresh', confidence: 1, logits: { A: 10, B: 0 } },
        { pathId: 'stale', confidence: 1, ageSteps: 8, logits: { B: 10, A: 0 } },
      ],
      { rule: 'probability-mean', decay: 0.8 },
    );
    assert.equal(fresh[0].token, 'A');
  });
});

describe('normalizeScores', () => {
  it('returns a probability distribution', () => {
    const normalized = normalizeScores([
      { token: 'A', score: 2 },
      { token: 'B', score: 1 },
    ]);
    const sum = normalized.reduce((acc, item) => acc + item.score, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9);
  });
});
