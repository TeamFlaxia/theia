/**
 * One round of the asynchronous ensemble.
 *
 * The host snapshots the canvas, fans the snapshot out to K experts, then feeds
 * whatever deltas arrive back into this reducer. Nothing waits for a quorum:
 * missing or late experts simply contribute no evidence this round, and stale
 * deltas are dropped. The reducer is pure, so a round can be replayed from the
 * same state and deltas to reproduce the exact canvas.
 */

import {
  addEvidence,
  agreement,
  type CanvasState,
  type CommitDecision,
  cloneCanvas,
  commitSpans,
  coverage,
  createCanvas,
  decayEvidence,
  openSpanCount,
  snapshot,
  spanAt,
} from './canvas.ts';
import { calibratedWeight, type ReliabilityState, recordOutcome } from './confidence.ts';
import {
  DEFAULT_GATE,
  DEFAULT_STOP,
  decideSpan,
  type GateConfig,
  type GateReason,
  type StopConfig,
  type StopReason,
  shouldStop,
} from './convergence.ts';
import { parseDelta } from './delta.ts';
import type { TheiaDelta, TheiaSpan } from './types.ts';

export interface EnsembleConfig extends GateConfig, StopConfig {
  /** Per-round evidence decay. 0..1. */
  decay: number;
  /** Hard cap on one delta's evidence weight. */
  maxWeight: number;
}

export const DEFAULT_ENSEMBLE: EnsembleConfig = {
  ...DEFAULT_GATE,
  ...DEFAULT_STOP,
  decay: 0.9,
  maxWeight: 4,
};

export interface EnsembleState {
  canvas: CanvasState;
  reliability: ReliabilityState;
  seenDeltaIds: Set<string>;
  round: number;
  noCommitStreak: number;
  history: RoundStats[];
}

export interface CommitRecord {
  spanId: string;
  text: string;
  expertSupport: number;
  weight: number;
  margin: number;
}

export interface RoundStats {
  round: number;
  received: number;
  applied: number;
  rejectedStale: number;
  rejectedInvalid: number;
  duplicate: number;
  commits: number;
  revisions: number;
  /** Revisions that replaced an already-committed span (v1 is always 0). */
  churn: number;
  openSpans: number;
  committedSpans: number;
  coverage: number;
  agreement: number;
  gateReasons: Partial<Record<GateReason, number>>;
  stopped: StopReason | null;
}

export interface ReduceOptions {
  config?: Partial<EnsembleConfig>;
  round?: number;
}

export interface ReduceResult {
  state: EnsembleState;
  stats: RoundStats;
  commits: CommitRecord[];
}

export function createEnsemble(
  text: string,
  spans: readonly TheiaSpan[],
  options: {
    round?: number;
    reliability?: ReliabilityState;
    config?: Partial<EnsembleConfig>;
  } = {},
): EnsembleState {
  return {
    canvas: createCanvas(text, spans),
    reliability: options.reliability ?? {},
    seenDeltaIds: new Set(),
    round: options.round ?? 0,
    noCommitStreak: 0,
    history: [],
  };
}

function resolveConfig(overrides?: Partial<EnsembleConfig>): EnsembleConfig {
  return { ...DEFAULT_ENSEMBLE, ...overrides };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Read just enough of an untrusted delta to tell stale from malformed. */
function claimedBaseVersion(value: unknown): number | null {
  if (!isRecord(value)) return null;
  const version = value.baseVersion;
  return typeof version === 'number' && Number.isInteger(version) && version >= 0 ? version : null;
}

/**
 * Apply one round of deltas.
 *
 * `deltas` is intentionally `unknown[]`: it comes from the network, and a
 * malformed proposal must be counted and skipped, never thrown into the chat
 * stream.
 */
export function reduceRound(
  state: EnsembleState,
  deltas: readonly unknown[],
  options: ReduceOptions = {},
): ReduceResult {
  const config = resolveConfig(options.config);
  const round = options.round ?? state.round + 1;
  const base = state.canvas;
  const baseSnapshot = snapshot(base);
  const canvas = cloneCanvas(base);
  decayEvidence(canvas, config.decay);
  // The reducer is replayed for idempotency, so reliability must not be mutated
  // through the caller's state.
  const reliability: ReliabilityState = Object.fromEntries(
    Object.entries(state.reliability).map(([expert, entry]) => [expert, { ...entry }]),
  );

  const stats: RoundStats = {
    round,
    received: Array.isArray(deltas) ? deltas.length : 0,
    applied: 0,
    rejectedStale: 0,
    rejectedInvalid: 0,
    duplicate: 0,
    commits: 0,
    revisions: 0,
    churn: 0,
    openSpans: 0,
    committedSpans: 0,
    coverage: 0,
    agreement: 0,
    gateReasons: {},
    stopped: null,
  };

  const accepted: TheiaDelta[] = [];
  const seen = new Set(state.seenDeltaIds);

  for (const raw of deltas) {
    const claimed = claimedBaseVersion(raw);
    if (claimed !== null && claimed !== baseSnapshot.version) {
      stats.rejectedStale += 1;
      continue;
    }
    let delta: TheiaDelta;
    try {
      delta = parseDelta(raw, baseSnapshot, { allowRevisions: config.allowRevisions });
    } catch {
      stats.rejectedInvalid += 1;
      continue;
    }
    if (seen.has(delta.id)) {
      stats.duplicate += 1;
      continue;
    }
    seen.add(delta.id);
    accepted.push(delta);
  }

  for (const delta of accepted) {
    const weight = calibratedWeight(delta, {
      round,
      decay: config.decay,
      maxWeight: config.maxWeight,
      reliability,
    });
    if (weight <= 0) continue;
    let applied = false;
    for (const op of delta.ops) {
      const span = spanAt(canvas, op.span[0], op.span[1]);
      if (!span || (!span.open && !config.allowRevisions)) continue;
      addEvidence(canvas, span, op.text, weight, delta.expert, round);
      applied = true;
    }
    if (applied) stats.applied += 1;
  }

  const decisions: CommitDecision[] = [];
  for (const span of canvas.spans) {
    const decision = decideSpan(span, round, config);
    stats.gateReasons[decision.reason] = (stats.gateReasons[decision.reason] ?? 0) + 1;
    if (!decision.commit || !decision.text) continue;
    const candidate = span.evidence.get(decision.text);
    if (!candidate) continue;
    decisions.push({
      span,
      text: decision.text,
      candidate,
      round,
      margin: decision.margin,
      support: decision.support,
    });
    if (!span.open) stats.revisions += 1;
  }

  for (const decision of decisions) {
    const committedCandidate = decision.candidate;
    for (const expert of decision.span.experts) {
      recordOutcome(reliability, expert, committedCandidate.experts.has(expert));
    }
  }

  const nextCanvas = commitSpans(canvas, decisions);
  stats.commits = decisions.length;
  stats.churn = stats.revisions;
  stats.openSpans = openSpanCount(nextCanvas);
  stats.committedSpans = nextCanvas.spans.length - stats.openSpans;
  stats.coverage = coverage(nextCanvas);
  stats.agreement = agreement(nextCanvas);

  const noCommitStreak = decisions.length > 0 ? 0 : state.noCommitStreak + 1;
  stats.stopped = shouldStop({ round, openSpans: stats.openSpans, noCommitStreak }, config);

  const commits: CommitRecord[] = decisions.map((decision) => ({
    spanId: decision.span.id,
    text: decision.text,
    expertSupport: decision.support,
    weight: decision.candidate.weight,
    margin: decision.margin,
  }));

  const nextState: EnsembleState = {
    canvas: nextCanvas,
    reliability,
    seenDeltaIds: seen,
    round,
    noCommitStreak,
    history: [...state.history, stats],
  };

  return { state: nextState, stats, commits };
}

export function isStopped(
  state: EnsembleState,
  config?: Partial<EnsembleConfig>,
): StopReason | null {
  return shouldStop(
    {
      round: state.round,
      openSpans: openSpanCount(state.canvas),
      noCommitStreak: state.noCommitStreak,
    },
    resolveConfig(config),
  );
}

export type { CanvasState };
