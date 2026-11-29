import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  agreement,
  coverage,
  createCanvas,
  MAX_CANVAS_CHARS,
  MAX_CANVAS_SPANS,
  snapshot,
} from '../src/lib/core/canvas.ts';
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
import { mergeTokenBlock, type TokenBlockProposal } from '../src/lib/core/merge.ts';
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

  it('rejects oversized span ids', () => {
    assert.throws(() => createCanvas('x'.repeat(65), [{ id: 's'.repeat(65), start: 0, end: 65 }]));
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

  it('enforces the 32-token block size when requested (SPEC T1)', () => {
    const snap = snapshot(createCanvas(TEXT, SPANS));
    const probs = Array.from({ length: 32 }, () => 0.9);
    const withBlock = delta({
      ops: [{ kind: 'replace', span: [0, 4], text: 'aaaa', tokenProbs: probs }],
    });
    assert.equal(
      parseDelta(withBlock, snap, { expectedTokenCount: 32 }).ops[0].tokenProbs?.length,
      32,
    );
    assert.throws(() => parseDelta(delta(), snap, { expectedTokenCount: 32 }));
    assert.throws(() =>
      parseDelta(
        delta({
          ops: [{ kind: 'replace', span: [0, 4], text: 'aaaa', tokenProbs: probs.slice(1) }],
        }),
        snap,
        { expectedTokenCount: 32 },
      ),
    );
    // 既定の parseDelta は任意のトークン数も受け付ける（後方互換）。
    assert.equal(parseDelta(delta(), snap).ops[0].text, 'コード');
  });
});

function proposal(
  expert: string,
  token: string,
  probability: number,
  overrides: Partial<TokenBlockProposal> = {},
): TokenBlockProposal {
  return {
    expert,
    tokens: [token],
    probabilities: [probability],
    confidence: 1,
    reliability: 1,
    ageSteps: 0,
    ...overrides,
  };
}

describe('token block merge', () => {
  it('weights by confidence, reliability and freshness', () => {
    const merged = mergeTokenBlock(
      [
        proposal('e0', 'a', 1, { confidence: 0.2 }),
        proposal('e1', 'b', 1),
        proposal('e2', 'a', 1, { ageSteps: 3 }),
      ],
      { decay: 0.5 },
    );
    assert.deepEqual(merged.tokens, ['b']);
    assert.deepEqual(merged.contributors, ['e1']);
  });

  it('penalises a token proposed by more experts', () => {
    const proposals = [
      proposal('e0', 'a', 0.5),
      proposal('e1', 'a', 0.5),
      proposal('e2', 'b', 0.5),
    ];
    assert.deepEqual(mergeTokenBlock(proposals, { repulsion: 0.3 }).tokens, ['b']);
    assert.deepEqual(mergeTokenBlock(proposals, { repulsion: 0 }).tokens, ['a']);
  });

  it('is independent of proposal order', () => {
    const forward = [proposal('e0', 'a', 0.9), proposal('e1', 'a', 0.9), proposal('e2', 'b', 0.8)];
    const merged = mergeTokenBlock(forward, { decay: 1 });
    assert.deepEqual(merged, mergeTokenBlock([...forward].reverse(), { decay: 1 }));
    assert.deepEqual(merged.tokens, ['a']);
  });

  it('merges all 32 positions and reports the selected probabilities', () => {
    const probs = Array.from({ length: 32 }, (_unused, index) => 0.5 + index / 100);
    const block = mergeTokenBlock(
      [
        {
          expert: 'e0',
          tokens: Array.from({ length: 32 }, () => 'x'),
          probabilities: probs,
          confidence: 0.9,
          reliability: 0.5,
          ageSteps: 0,
        },
      ],
      { decay: 1 },
    );
    assert.equal(block.tokens.length, 32);
    assert.equal(block.probabilities.length, 32);
    assert.ok(block.confidence > 0 && block.confidence <= 1);
    assert.deepEqual(block.contributors, ['e0']);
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
    const committed = first.state.canvas.spans[0];
    const second = round(first.state, [
      delta({
        id: 'b',
        expert: 'math',
        confidence: 1,
        baseVersion: first.state.canvas.version,
        round: 2,
        ops: [
          {
            kind: 'replace',
            span: [committed.start, committed.end],
            text: 'beta',
          },
        ],
      }),
    ]);
    assert.equal(second.stats.commits, 0);
    assert.equal(second.stats.rejectedLocked, 1);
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
      [delta({ id: 'd', expert: 'math', confidence: 1, ...replaceFirst(state, 'delta') })],
      enabled,
    );
    assert.equal(fourth.stats.commits, 0);
    assert.equal(fourth.stats.gateReasons.budget, 1);
  });

  it('merges 8 expert token vectors before the commit gates', () => {
    const probs = Array.from({ length: 32 }, () => 0.9);
    const deltas = Array.from({ length: 8 }, (_unused, index) => ({
      id: `d_e${index}`,
      expert: `e${index}`,
      baseVersion: 0,
      round: 1,
      confidence: 0.9,
      ops: [
        {
          kind: 'replace' as const,
          span: [0, 4] as [number, number],
          text: index < 5 ? 'aaaa' : 'bbbb',
          tokenProbs: probs,
        },
      ],
    }));
    const result = reduceRound(createEnsemble(TEXT, SPANS), deltas, {
      config: config(),
      expectedTokenCount: 32,
      merge: {},
    });
    assert.equal(result.stats.received, 8);
    // マージで勝った 5 expert だけが証拠として残る。
    assert.equal(result.stats.applied, 5);
    assert.equal(result.stats.commits, 1);
    assert.match(result.state.canvas.text, /^aaaa と ____$/);
    assert.equal(result.stats.agreement, 1);
  });

  it('drops a delta whose tokenProbs do not match the block size', () => {
    const result = reduceRound(
      createEnsemble(TEXT, SPANS),
      [
        delta({
          id: 'short',
          ops: [{ kind: 'replace', span: [0, 4], text: 'aaaa', tokenProbs: [0.9, 0.9, 0.9, 0.9] }],
        }),
      ],
      { config: config(), expectedTokenCount: 32, merge: {} },
    );
    assert.equal(result.stats.rejectedInvalid, 1);
    assert.equal(result.stats.applied, 0);
    assert.equal(result.stats.commits, 0);
  });

  it('reports coverage, agreement, and completion', () => {
    const state = createEnsemble(TEXT, SPANS);
    const result = round(
      state,
      [
        delta({
          id: 'a',
          expert: 'code',
          ops: [{ kind: 'replace', span: [0, 4], text: 'alpha beta' }],
        }),
        delta({
          id: 'b',
          expert: 'math',
          ops: [{ kind: 'replace', span: [7, 11], text: 'gamma delta' }],
        }),
      ],
      { minStopRounds: 1 },
    );
    assert.equal(result.stats.commits, 2);
    assert.equal(result.stats.coverage, 1);
    assert.equal(result.stats.openSpans, 0);
    assert.equal(result.stats.stopped, 'complete');
    assert.equal(coverage(result.state.canvas), 1);
    assert.ok(agreement(result.state.canvas) > 0);
  });

  it('runs at least four rounds before declaring completion', () => {
    let state = createEnsemble(TEXT, SPANS);
    for (let roundIndex = 1; roundIndex <= 3; roundIndex += 1) {
      const result = round(
        state,
        roundIndex === 1
          ? [
              delta({
                id: 'a',
                expert: 'code',
                ops: [{ kind: 'replace', span: [0, 4], text: 'alpha beta gamma' }],
              }),
              delta({
                id: 'b',
                expert: 'math',
                ops: [{ kind: 'replace', span: [7, 11], text: 'delta epsilon' }],
              }),
            ]
          : [],
      );
      assert.equal(result.stats.stopped, null);
      state = result.state;
    }
    assert.equal(round(state, []).stats.stopped, 'complete');
  });

  it('rejects degenerate commits and lets a later round use the updated canvas', () => {
    const first = round(createEnsemble(TEXT, SPANS), [
      delta({
        id: 'a',
        expert: 'code',
        ops: [{ kind: 'replace', span: [0, 4], text: ',,,,,,,,,' }],
      }),
    ]);
    assert.equal(first.stats.gateReasons.degenerate, 1);
    assert.equal(first.stats.commits, 0);
    assert.equal(first.stats.openSpans, 2);

    const span = first.state.canvas.spans[0];
    const second = round(first.state, [
      delta({
        id: 'b',
        expert: 'math',
        round: 2,
        baseVersion: first.state.canvas.version,
        ops: [{ kind: 'replace', span: [span.start, span.end], text: 'real text' }],
      }),
    ]);
    assert.equal(first.state.canvas.version, 0);
    assert.equal(second.stats.commits, 1);
    assert.equal(second.state.canvas.version, 1);
    assert.match(second.state.canvas.text, /^real text と ____$/);
  });

  it('commits the best candidate once via fallback after the minimum rounds', () => {
    const text = 'a,,,,,,,,,,'; // 1 文字だけ英字、句読点比 > 0.9
    let state = createEnsemble(TEXT, SPANS);
    for (let roundIndex = 1; roundIndex <= 3; roundIndex += 1) {
      const result = round(state, [
        delta({
          id: `bad_${roundIndex}`,
          round: roundIndex,
          ops: [{ kind: 'replace', span: [0, 4], text }],
        }),
      ]);
      assert.equal(result.stats.commits, 0);
      assert.equal(result.stats.gateReasons.degenerate, 1);
      assert.equal(result.stats.commitReason, undefined);
      state = result.state;
    }

    const fallback = round(state, [
      delta({
        id: 'bad_4',
        round: 4,
        ops: [{ kind: 'replace', span: [0, 4], text }],
      }),
    ]);
    assert.equal(fallback.stats.commits, 1);
    assert.equal(fallback.stats.commitReason, 'fallback-best');
    assert.equal(fallback.stats.gateReasons['fallback-best'], 1);
    assert.match(fallback.state.canvas.text, /^a,,,,,,,,,, と ____$/);

    // 確定後は理由 'unchanged' / 'degenerate' のままで、再フォールバックしない。
    assert.equal(round(fallback.state, []).stats.commits, 0);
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

describe('ensemble hardening', () => {
  it('breaks equal-weight ties by code unit, independent of delta order', () => {
    const first = delta({
      id: 'a',
      expert: 'code',
      confidence: 1,
      ops: [{ kind: 'replace', span: [0, 4], text: 'ab' }],
    });
    const second = delta({
      id: 'b',
      expert: 'math',
      confidence: 1,
      ops: [{ kind: 'replace', span: [0, 4], text: 'a\u00ADb' }],
    });
    const options = { config: config({ margin: 0 }) };
    const forward = reduceRound(createEnsemble(TEXT, SPANS), [first, second], options);
    const reverse = reduceRound(createEnsemble(TEXT, SPANS), [second, first], options);
    assert.equal(forward.state.canvas.text, reverse.state.canvas.text);
    assert.match(forward.state.canvas.text, /^ab /);
  });

  it('rejects experts the host did not dispatch', () => {
    const state = createEnsemble(TEXT, SPANS);
    const result = reduceRound(
      state,
      [
        delta({
          id: 'a',
          expert: 'evil-a',
          ops: [{ kind: 'replace', span: [0, 4], text: 'evil' }],
        }),
        delta({
          id: 'b',
          expert: 'evil-b',
          ops: [{ kind: 'replace', span: [0, 4], text: 'evil' }],
        }),
      ],
      { config: config({ minSupport: 2 }), allowedExperts: ['code'] },
    );
    assert.equal(result.stats.rejectedExpert, 2);
    assert.equal(result.stats.commits, 0);
  });

  it('rejects a node that claims a different round or base version', () => {
    const state = createEnsemble(TEXT, SPANS);
    const roundMismatch = reduceRound(state, [delta({ round: 9 })], {
      config: config(),
      expectedRound: 1,
    });
    assert.equal(roundMismatch.stats.rejectedStale, 1);
    const baseMismatch = reduceRound(state, [delta({ baseVersion: 9 })], {
      config: config(),
      expectedBaseVersion: 0,
    });
    assert.equal(baseMismatch.stats.rejectedStale, 1);
  });

  it('does not pollute the prototype through expert names', () => {
    const state: ReliabilityState = {};
    assert.equal(reliabilityOf(state, '__proto__'), 0.5);
    recordOutcome(state, '__proto__', true);
    assert.equal(({} as { alpha?: number }).alpha, undefined);
    assert.ok(reliabilityOf(state, '__proto__') > 0.5);

    const result = reduceRound(
      createEnsemble(TEXT, SPANS),
      [delta({ id: 'p', expert: '__proto__' })],
      { config: config() },
    );
    assert.equal(result.stats.commits, 1);
    assert.equal(({} as { alpha?: number }).alpha, undefined);
  });

  it('does not burn an id on a zero-weight delta', () => {
    const state = createEnsemble(TEXT, SPANS);
    const zero = reduceRound(state, [delta({ id: 'z', confidence: 0 })], {
      config: config(),
    });
    assert.equal(zero.stats.skippedZeroWeight, 1);
    assert.equal(zero.stats.applied, 0);
    const retry = reduceRound(zero.state, [delta({ id: 'z', confidence: 1 })], {
      config: config(),
    });
    assert.equal(retry.stats.commits, 1);
  });

  it('counts redelivery as duplicate even after a version bump', () => {
    const first = reduceRound(createEnsemble(TEXT, SPANS), [delta({ id: 'a' })], {
      config: config(),
    });
    const resend = reduceRound(first.state, [delta({ id: 'a' })], { config: config() });
    assert.equal(resend.stats.duplicate, 1);
    assert.equal(resend.stats.rejectedStale, 0);
  });

  it('tolerates a non-array delta batch', () => {
    const result = reduceRound(createEnsemble(TEXT, SPANS), null as never, {
      config: config(),
    });
    assert.equal(result.stats.received, 0);
    assert.equal(result.stats.commits, 0);
  });

  it('does not stop at coverage while revisions are enabled', () => {
    const enabled = config({
      allowRevisions: true,
      revisionBudget: 2,
      minSupport: 1,
      margin: 0.01,
    });
    const state = reduceRound(
      createEnsemble(TEXT, SPANS),
      [
        delta({
          id: 'a',
          ops: [
            { kind: 'replace', span: [0, 4], text: 'alpha' },
            { kind: 'replace', span: [7, 11], text: 'beta' },
          ],
        }),
      ],
      { config: enabled },
    ).state;
    const covered = reduceRound(state, [], { config: enabled });
    assert.equal(covered.stats.openSpans, 0);
    assert.equal(covered.stats.stopped, null);
    let current = covered.state;
    for (let index = 0; index < 3; index += 1) {
      current = reduceRound(current, [], { config: enabled }).state;
    }
    const stalled = reduceRound(current, [], { config: enabled });
    assert.equal(stalled.stats.stopped, 'stalled');
  });

  it('honours the revision cooldown', () => {
    const enabled = config({
      allowRevisions: true,
      revisionBudget: 3,
      cooldownRounds: 2,
      decay: 0.5,
      minSupport: 1,
      margin: 0.01,
    });
    const first = reduceRound(
      createEnsemble(TEXT, SPANS),
      [delta({ id: 'a', ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }] })],
      { config: enabled },
    );
    const span = first.state.canvas.spans[0];
    const second = reduceRound(
      first.state,
      [
        delta({
          id: 'b',
          expert: 'math',
          confidence: 1,
          baseVersion: first.state.canvas.version,
          round: 2,
          ops: [{ kind: 'replace', span: [span.start, span.end], text: 'beta' }],
        }),
      ],
      { config: enabled },
    );
    assert.equal(second.stats.commits, 0);
    assert.equal(second.stats.gateReasons.cooldown, 1);
  });

  it('commits multiple spans and rebases later offsets', () => {
    const result = reduceRound(
      createEnsemble(TEXT, SPANS),
      [
        delta({ id: 'a', ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }] }),
        delta({
          id: 'b',
          expert: 'math',
          ops: [{ kind: 'replace', span: [7, 11], text: 'beta' }],
        }),
      ],
      { config: config() },
    );
    assert.equal(result.stats.commits, 2);
    assert.equal(result.state.canvas.text, 'alpha と beta');
    assert.deepEqual(
      result.state.canvas.spans.map((span) => [span.start, span.end]),
      [
        [0, 5],
        [8, 12],
      ],
    );
  });

  it('keeps agreement after committed evidence decays', () => {
    let state = reduceRound(createEnsemble(TEXT, SPANS), [delta({ id: 'a' })], {
      config: config({ decay: 0.5 }),
    }).state;
    for (let index = 0; index < 60; index += 1) {
      state = reduceRound(state, [], { config: config({ decay: 0.5, patience: 1000 }) }).state;
    }
    assert.ok(agreement(state.canvas) > 0);
  });

  it('aggregates one expert deterministically across two texts', () => {
    const apple = delta({
      id: 'a',
      expert: 'code',
      confidence: 1,
      ops: [{ kind: 'replace', span: [0, 4], text: 'apple' }],
    });
    const banana = delta({
      id: 'b',
      expert: 'code',
      confidence: 1,
      ops: [{ kind: 'replace', span: [0, 4], text: 'banana' }],
    });
    const options = { config: config({ margin: 0 }) };
    const forward = reduceRound(createEnsemble(TEXT, SPANS), [apple, banana], options);
    const reverse = reduceRound(createEnsemble(TEXT, SPANS), [banana, apple], options);
    assert.equal(forward.state.canvas.text, reverse.state.canvas.text);
    assert.match(forward.state.canvas.text, /^apple /);
    assert.equal(forward.stats.applied, 1);
    assert.equal(forward.stats.superseded, 1);
  });

  it('classifies a malformed delta as invalid even when the span is closed', () => {
    const first = reduceRound(
      createEnsemble(TEXT, SPANS),
      [delta({ id: 'a', ops: [{ kind: 'replace', span: [0, 4], text: 'alpha' }] })],
      { config: config() },
    );
    const span = first.state.canvas.spans[0];
    const bad = reduceRound(
      first.state,
      [
        delta({
          id: 'bad',
          confidence: 3,
          baseVersion: first.state.canvas.version,
          round: 2,
          ops: [{ kind: 'replace', span: [span.start, span.end], text: 'beta' }],
        }),
      ],
      { config: config() },
    );
    assert.equal(bad.stats.rejectedInvalid, 1);
    assert.equal(bad.stats.rejectedLocked, 0);
  });

  it('drops a commit that would grow the canvas past its cap', () => {
    const text = 'x'.repeat(63_990) + '____';
    const state = createEnsemble(text, [{ id: 'a', start: 63_990, end: 63_994 }]);
    const result = reduceRound(
      state,
      [
        delta({
          id: 'a',
          ops: [{ kind: 'replace', span: [63_990, 63_994], text: 'y'.repeat(512) }],
        }),
      ],
      { config: config() },
    );
    assert.equal(result.stats.rejectedOversize, 1);
    assert.equal(result.stats.commits, 0);
    assert.equal(result.state.canvas.text, text);
  });

  it('rejects a NUL in an expert id', () => {
    const result = reduceRound(
      createEnsemble(TEXT, SPANS),
      [delta({ id: 'nul', expert: 'code\u0000x' })],
      { config: config() },
    );
    assert.equal(result.stats.rejectedInvalid, 1);
  });

  it('classifies a non-integer expected round as invalid', () => {
    const result = reduceRound(createEnsemble(TEXT, SPANS), [delta({ round: Number.NaN })], {
      config: config(),
      expectedRound: 1,
    });
    assert.equal(result.stats.rejectedInvalid, 1);
    assert.equal(result.stats.rejectedStale, 0);
  });

  it('completes an empty canvas even when revisions are enabled', () => {
    const result = reduceRound(createEnsemble('', []), [], {
      config: config({ allowRevisions: true, minStopRounds: 1 }),
    });
    assert.equal(result.stats.stopped, 'complete');
  });

  it('bounds canvas text and spans', () => {
    assert.throws(() => createCanvas('x'.repeat(MAX_CANVAS_CHARS + 1), []));
    const spans = Array.from({ length: MAX_CANVAS_SPANS + 1 }, (_, index) => ({
      id: `s${index}`,
      start: index,
      end: index + 1,
    }));
    assert.throws(() => createCanvas('x'.repeat(spans.length), spans));
  });
});
