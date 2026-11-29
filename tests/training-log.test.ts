import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { CommitRecord, RoundStats } from '../src/lib/core/ensemble.ts';
import type { TheiaCanvas } from '../src/lib/core/types.ts';
import {
  type CommitLogEntry,
  createInMemoryTrainingLog,
  entriesFromRound,
  toEsRound,
  toGrpoRound,
  toSftRound,
} from '../src/lib/server/training-log.ts';

function entry(overrides: Partial<CommitLogEntry> = {}): CommitLogEntry {
  return {
    round: 1,
    canvasVersion: 0,
    expert: 'code',
    confidence: 0.8,
    tokenProbs: [0.8, 0.9],
    ops: [{ kind: 'replace', span: [2, 7], text: 'Crowd', tokenProbs: [0.8, 0.9] }],
    committedText: 'Crowd',
    margin: 0.4,
    support: 2,
    received: 3,
    agreement: 0.75,
    latencyMs: 12,
    timestamp: 1_700_000_000_000,
    ...overrides,
  };
}

function stats(overrides: Partial<RoundStats> = {}): RoundStats {
  return {
    round: 1,
    received: 3,
    applied: 2,
    rejectedStale: 0,
    rejectedInvalid: 0,
    rejectedLocked: 0,
    rejectedExpert: 0,
    skippedZeroWeight: 0,
    superseded: 1,
    rejectedOversize: 0,
    pollFailures: 0,
    duplicate: 0,
    commits: 1,
    revisions: 0,
    churn: 0,
    openSpans: 2,
    committedSpans: 1,
    coverage: 1 / 3,
    agreement: 0.75,
    gateReasons: { commit: 1, 'no-evidence': 2 },
    stopped: null,
    ...overrides,
  };
}

const canvas: TheiaCanvas = {
  version: 0,
  text: 'A ____',
  spans: [{ id: 's1', start: 2, end: 6, open: true }],
};

function delta(expert: string, text: string, tokenProbs: number[]): unknown {
  return {
    id: `d_${expert}`,
    expert,
    baseVersion: 0,
    round: 1,
    confidence: 0.8,
    ops: [{ kind: 'replace', span: [2, 6], text, tokenProbs }],
  };
}

describe('in-memory training log', () => {
  it('accumulates entries and returns defensive copies', () => {
    const log = createInMemoryTrainingLog();
    assert.deepEqual(log.readAll(), []);

    const first = entry();
    log.append(first);
    log.append(entry({ round: 2, committedText: 'Math' }));
    assert.equal(log.readAll().length, 2);
    assert.deepEqual(log.readAll()[0], first);

    const snapshot = log.readAll();
    snapshot[0].committedText = 'tampered';
    assert.equal(log.readAll()[0].committedText, 'Crowd');
  });

  it('keeps only the most recent entries when bounded', () => {
    const log = createInMemoryTrainingLog(2);
    log.append(entry({ round: 1 }));
    log.append(entry({ round: 2 }));
    log.append(entry({ round: 3 }));
    assert.deepEqual(
      log.readAll().map((item) => item.round),
      [2, 3],
    );
  });
});

describe('entriesFromRound', () => {
  it('binds a CommitRecord and RoundStats to the winning delta only', () => {
    const commits: CommitRecord[] = [
      { spanId: 's1', text: '____', expertSupport: 2, weight: 0.9, margin: 0.4 },
    ];
    const entries = entriesFromRound({
      commits,
      stats: stats(),
      canvas,
      deltas: [delta('code', '____', [0.8, 0.9]), delta('evil', 'BAD', [0.1])],
      canvasVersion: 0,
      latencyMs: 12,
      timestamp: 123,
      conversationId: 'conv_1',
    });

    assert.equal(entries.length, 1);
    assert.deepEqual(entries[0], {
      round: 1,
      canvasVersion: 0,
      expert: 'code',
      confidence: 0.8,
      tokenProbs: [0.8, 0.9],
      ops: [{ kind: 'replace', span: [2, 6], text: '____', tokenProbs: [0.8, 0.9] }],
      committedText: '____',
      margin: 0.4,
      support: 2,
      received: 3,
      agreement: 0.75,
      latencyMs: 12,
      timestamp: 123,
      conversationId: 'conv_1',
    });
  });

  it('falls back to a synthetic op when no delta matches', () => {
    const entries = entriesFromRound({
      commits: [{ spanId: 's1', text: '____', expertSupport: 1, weight: 0.5, margin: 0.2 }],
      stats: stats(),
      canvas,
      deltas: [],
      canvasVersion: 0,
      latencyMs: 5,
      timestamp: 1,
    });
    assert.equal(entries[0].expert, 'base');
    assert.deepEqual(entries[0].ops, [{ kind: 'replace', span: [2, 6], text: '____' }]);
    assert.deepEqual(entries[0].tokenProbs, []);
    assert.equal(entries[0].conversationId, undefined);
  });
});

describe('offline training JSON', () => {
  it('toEsRound emits alpha and samples with the assumed margin*support reward', () => {
    const json = toEsRound(
      [entry(), entry({ expert: 'math', committedText: 'Solve', margin: 0.5, support: 1 })],
      0.25,
    );
    assert.equal(json.alpha, 0.25);
    assert.equal(json.samples.length, 2);
    assert.deepEqual(json.samples[0], {
      expert: 'code',
      committedText: 'Crowd',
      confidence: 0.8,
      margin: 0.4,
      support: 2,
      reward: 0.8,
    });
    assert.equal(json.samples[1].reward, 0.5);
  });

  it('toSftRound carries lr and the caller-supplied cache activity x', () => {
    const json = toSftRound([entry()], 0.0001, 0.42);
    assert.equal(json.task, 'sft');
    assert.equal(json.lr, 0.0001);
    assert.equal(json.x, 0.42);
    assert.equal(json.samples.length, 1);
    assert.equal(json.samples[0].text, 'Crowd');
    assert.equal(json.samples[0].weight, 0.64);
  });

  it('rejects non-positive alpha and lr (the Rust CLI requires positive rates)', () => {
    for (const bad of [0, -0.01, Number.NaN, Number.POSITIVE_INFINITY, '0.1' as never]) {
      assert.throws(() => toEsRound([entry()], bad as number), /alpha_must_be_positive/);
      assert.throws(() => toSftRound([entry()], bad as number, 0), /lr_must_be_positive/);
      assert.throws(() => toGrpoRound([entry()], bad as number, 0), /lr_must_be_positive/);
    }
    assert.equal(toEsRound([entry()], 0.01).alpha, 0.01);
    assert.equal(toSftRound([entry()], 0.001, 0).lr, 0.001);
    assert.equal(toGrpoRound([entry()], 0.001, 0).lr, 0.001);
  });

  it('toGrpoRound groups samples by conversation and z-scores rewards inside a group', () => {
    const json = toGrpoRound(
      [
        entry({ conversationId: 'conv_1', margin: 0.4, support: 2 }),
        entry({ conversationId: 'conv_1', expert: 'math', margin: 0.2, support: 1 }),
        entry({ conversationId: 'conv_2', margin: 0.3, support: 1 }),
      ],
      0.0002,
      0.7,
    );
    assert.equal(json.task, 'grpo');
    assert.equal(json.lr, 0.0002);
    assert.equal(json.x, 0.7);
    assert.equal(json.groups.length, 2);
    assert.equal(json.groups[0].conversationId, 'conv_1');
    assert.deepEqual(
      json.groups[0].samples.map((sample) => sample.reward),
      [0.8, 0.2],
    );
    assert.deepEqual(
      json.groups[0].samples.map((sample) => sample.advantage),
      [0.3, -0.3],
    );
    assert.equal(json.groups[1].samples[0].advantage, 0);
  });
});
