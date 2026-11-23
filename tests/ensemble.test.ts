import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { agreement, coverage, createCanvas, snapshot } from '../src/lib/core/canvas.ts';
import {
  calibratedWeight,
  type ReliabilityState,
  recordOutcome,
  reliabilityOf,
} from '../src/lib/core/confidence.ts';
import { deltaConfidence, deltaTokenProbability, parseDelta } from '../src/lib/core/delta.ts';
import {
  createEnsemble,
  type EnsembleConfig,
  type EnsembleState,
  reduceRound,
} from '../src/lib/core/ensemble.ts';
import type { TheiaDelta } from '../src/lib/core/types.ts';

const TEXT = '____ と ____';
const SPANS = [
  { id: 'a', start: 0, end: 4 },
  { id: 'b', start: 7, end: 11 },
];

function delta(overrides: Partial<TheiaDelta> = {}): TheiaDelta {
  return {
    id: 'd1',
    expert: 'code',
    baseVersion: 0,
    round: 1,
    confidence: 1,
    ops: [{ kind: 'replace', span: [0, 4], text: 'コード' }],
    ...overrides,
  };
}

function config(overrides: Partial<EnsembleConfig> = {}): Partial<EnsembleConfig> {
  return { decay: 1, ...overrides };
}

function round(
  state: EnsembleState,
  deltas: readonly unknown[],
  overrides: Partial<EnsembleConfig> = {},
) {
  return reduceRound(state, deltas, { config: config(overrides) });
}

describe('canvas', () => {
  it('creates one open slot per span and serializes them', () => {
    const canvas = createCanvas(TEXT, SPANS);
    assert.equal(canvas.spans.length, 2);
    assert.equal(
      canvas.spans.every((span) => span.open),
      true,
    );
    const snap = snapshot(canvas);
    assert.equal(snap.version, 0);
    assert.deepEqual(
      snap.spans.filter((span) => span.open).map((span) => span.id),
      ['a', 'b'],
    );
  });

  it('rejects overlapping or out-of-bounds spans', () => {
    assert.throws(() =>
      createCanvas(TEXT, [
        { id: 'a', start: 0, end: 6 },
        { id: 'b', start: 5, end: 9 },
      ]),
    );
    assert.throws(() => createCanvas(TEXT, [{ id: 'a', start: 0, end: 12 }]));
    assert.throws(() =>
      createCanvas(TEXT, [
        { id: 'a', start: 0, end: 4 },
        { id: 'a', start: 7, end: 11 },
      ]),
    );
  });
});

describe('delta validation', () => {
  it('accepts a replace on an open span', () => {
    const parsed = parseDelta(delta(), snapshot(createCanvas(TEXT, SPANS)));
    assert.equal(parsed.ops[0].text, 'コード');
  });

  it('rejects ops outside an open span, duplicate spans, and oversized text', () => {
    const snap = snapshot(createCanvas(TEXT, SPANS));
    assert.throws(() =>
      parseDelta(delta({ ops: [{ kind: 'replace', span: [4, 6], text: 'x' }] }), snap),
    );
    assert.throws(() =>
      parseDelta(
        delta({
          ops: [
            { kind: 'replace', span: [0, 4], text: 'x' },
            { kind: 'replace', span: [0, 4], text: 'y' },
          ],
        }),
        snap,
      ),
    );
    assert.throws(() =>
      parseDelta(delta({ ops: [{ kind: 'replace', span: [0, 4], text: 'x'.repeat(513) }] }), snap),
    );
    assert.throws(() =>
      parseDelta(delta({ ops: [{ kind: 'replace', span: [0, 4], text: '' }] }), snap),
    );
  });

  it('rejects bad confidence and unsupported op kinds', () => {
    const snap = snapshot(createCanvas(TEXT, SPANS));
    assert.throws(() => parseDelta(delta({ confidence: 1.5 }), snap));
    assert.throws(() =>
      parseDelta(delta({ ops: [{ kind: 'insert', at: 0, text: 'x' } as never] }), snap),
    );
  });

  it('derives a geometric-mean token probability', () => {
    const withProbs = delta({
      ops: [{ kind: 'replace', span: [0, 4], text: 'abcd', tokenProbs: [0.81, 0.81] }],
    });
    assert.ok(Math.abs((deltaTokenProbability(withProbs) ?? 0) - 0.81) < 1e-9);
    assert.equal(deltaTokenProbability(delta()), null);
    assert.equal(deltaConfidence(withProbs), 0.81);
    assert.equal(deltaConfidence(delta({ confidence: 0.4 })), 0.4);
  });
});

describe('confidence', () => {
  it('updates a Beta reliability and caps observations', () => {
    const state: ReliabilityState = {};
    assert.equal(reliabilityOf(state, 'code'), 0.5);
    recordOutcome(state, 'code', true);
    assert.ok(reliabilityOf(state, 'code') > 0.5);
    for (let i = 0; i < 200; i += 1) recordOutcome(state, 'code', true);
    const entry = state.code;
    assert.ok(entry.alpha + entry.beta <= 64.000001);
  });

  it('decays a stale proposal', () => {
    const state: ReliabilityState = {};
    const fresh = calibratedWeight(delta(), {
      round: 1,
      decay: 0.9,
      maxWeight: 4,
      reliability: state,
    });
    const stale = calibratedWeight(delta({ round: 1 }), {
      round: 6,
      decay: 0.9,
      maxWeight: 4,
      reliability: state,
    });
    assert.ok(stale < fresh);
    assert.equal(fresh, 0.5);
  });
});

describe('ensemble rounds', () => {
  it('commits a span once a proposal clears the gate', () => {
    const state = createEnsemble(TEXT, SPANS);
    const result = round(state, [delta()]);
    assert.equal(result.stats.applied, 1);
    assert.equal(result.stats.commits, 1);
    assert.equal(result.stats.openSpans, 1);
    assert.match(result.state.canvas.text, /^コード と ____$/);
  });

  it('rejects stale, malformed, and duplicate deltas without throwing', () => {
    const state = createEnsemble(TEXT, SPANS);
    const result = round(state, [
      delta({ id: 'stale', baseVersion: 9 }),
      delta({ id: 'bad', confidence: 3 }),
      delta({ id: 'dupe' }),
      delta({ id: 'dupe' }),
    ]);
    assert.equal(result.stats.rejectedStale, 1);
    assert.equal(result.stats.rejectedInvalid, 1);
    assert.equal(result.stats.duplicate, 1);
    assert.equal(result.stats.commits, 1);
  });

  it('is deterministic regardless of delta order', () => {
    const a = delta({
      id: 'a',
      expert: 'code',
      confidence: 1,
      ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }],
    });
    const b = delta({
      id: 'b',
      expert: 'math',
      confidence: 0.8,
      ops: [{ kind: 'replace', span: [0, 4], text: 'beta' }],
    });
    const first = round(createEnsemble(TEXT, SPANS), [a, b]);
    const second = round(createEnsemble(TEXT, SPANS), [b, a]);
    assert.equal(first.state.canvas.text, second.state.canvas.text);
    assert.equal(first.state.canvas.text, 'alpha と ____');
  });

  it('waits for enough distinct support', () => {
    const a = delta({
      id: 'a',
      expert: 'code',
      ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }],
    });
    const b = delta({
      id: 'b',
      expert: 'math',
      ops: [{ kind: 'replace', span: [0, 4], text: 'beta' }],
    });
    const first = round(createEnsemble(TEXT, SPANS), [a, b], { minSupport: 2 });
    assert.equal(first.stats.commits, 0);
    assert.equal(first.stats.gateReasons.support, 1);
    const second = round(
      first.state,
      [delta({ id: 'c', expert: 'chat', ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }] })],
      { minSupport: 2, minRounds: 1 },
    );
    assert.equal(second.stats.commits, 1);
    assert.match(second.state.canvas.text, /^alpha/);
  });

  it('requires persistence when minRounds is set', () => {
    const state = createEnsemble(TEXT, SPANS);
    const first = round(state, [delta({ id: 'a' })], { minRounds: 2 });
    assert.equal(first.stats.commits, 0);
    assert.equal(first.stats.gateReasons.persistence, 1);
    const second = round(first.state, [delta({ id: 'b' })], { minRounds: 2 });
    assert.equal(second.stats.commits, 1);
  });

  it('does not oscillate when revisions are disabled (v1)', () => {
    const state = createEnsemble(TEXT, SPANS);
    const first = round(state, [
      delta({ id: 'a', confidence: 0.6, ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }] }),
    ]);
    assert.equal(first.stats.commits, 1);
    const second = round(first.state, [
      delta({
        id: 'b',
        expert: 'math',
        confidence: 1,
        ops: [{ kind: 'replace', span: [0, 4], text: 'beta' }],
      }),
    ]);
    assert.equal(second.stats.commits, 0);
    assert.equal(second.stats.gateReasons.locked, 1);
    assert.match(second.state.canvas.text, /^alpha/);
  });

  it('revises with a cooldown and revision budget when enabled', () => {
    const enabled = {
      allowRevisions: true,
      revisionBudget: 2,
      minSupport: 1,
      decay: 0.9,
      margin: 0.01,
    };
    const replaceFirst = (state: EnsembleState, text: string) => {
      const span = state.canvas.spans[0];
      return {
        baseVersion: state.canvas.version,
        round: state.round + 1,
        ops: [{ kind: 'replace' as const, span: [span.start, span.end] as [number, number], text }],
      };
    };
    let state = createEnsemble(TEXT, SPANS);
    const first = round(
      state,
      [delta({ id: 'a', confidence: 0.6, ...replaceFirst(state, 'alpha') })],
      enabled,
    );
    assert.equal(first.stats.commits, 1);
    state = first.state;

    const second = round(
      state,
      [delta({ id: 'b', expert: 'math', confidence: 1, ...replaceFirst(state, 'beta') })],
      enabled,
    );
    assert.equal(second.stats.commits, 1);
    assert.equal(second.stats.revisions, 1);
    assert.equal(second.stats.churn, 1);
    assert.match(second.state.canvas.text, /^beta/);
    state = second.state;

    const third = round(
      state,
      [delta({ id: 'c', expert: 'chat', confidence: 1, ...replaceFirst(state, 'gamma') })],
      enabled,
    );
    assert.equal(third.stats.commits, 1);
    state = third.state;

    const fourth = round(
      state,
      [delta({ id: 'd', expert: 'code', confidence: 1, ...replaceFirst(state, 'delta') })],
      enabled,
    );
    assert.equal(fourth.stats.commits, 0);
    assert.equal(fourth.stats.gateReasons.budget, 1);
  });

  it('reports coverage, agreement, and completion', () => {
    const state = createEnsemble(TEXT, SPANS);
    const result = round(state, [
      delta({ id: 'a', expert: 'code', ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }] }),
      delta({ id: 'b', expert: 'math', ops: [{ kind: 'replace', span: [7, 11], text: 'beta' }] }),
    ]);
    assert.equal(result.stats.commits, 2);
    assert.equal(result.stats.coverage, 1);
    assert.equal(result.stats.openSpans, 0);
    assert.equal(result.stats.stopped, 'complete');
    assert.equal(coverage(result.state.canvas), 1);
    assert.ok(agreement(result.state.canvas) > 0);
  });

  it('stalls after the patience window with no commits', () => {
    let state = createEnsemble(TEXT, SPANS);
    for (let roundIndex = 0; roundIndex < 3; roundIndex += 1) {
      const result = round(state, []);
      state = result.state;
    }
    assert.equal(state.noCommitStreak, 3);
    const stopped = round(state, []);
    assert.equal(stopped.stats.stopped, 'stalled');
  });

  it('updates reliability from committed support', () => {
    const state = createEnsemble(TEXT, SPANS);
    const result = round(state, [delta({ id: 'a', expert: 'code' })]);
    assert.equal(result.stats.commits, 1);
    assert.ok(reliabilityOf(result.state.reliability, 'code') > 0.5);
  });

  it('leaves the input state untouched (replay-safe)', () => {
    const state = createEnsemble(TEXT, SPANS);
    const before = state.canvas.text;
    const beforeReliability = reliabilityOf(state.reliability, 'code');
    const result = round(state, [delta({ id: 'a', expert: 'code' })]);
    assert.equal(state.canvas.text, before);
    assert.equal(reliabilityOf(state.reliability, 'code'), beforeReliability);
    assert.notEqual(result.state.canvas.text, before);
  });
});
