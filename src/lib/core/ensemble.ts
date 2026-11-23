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
  MAX_CANVAS_CHARS,
  openSpanCount,
  snapshot,
  spanAt,
} from './canvas.ts';
import {
  calibratedWeight,
  cloneReliability,
  type ReliabilityState,
  recordOutcome,
} from './confidence.ts';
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
import { DeltaLockError, parseDelta } from './delta.ts';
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
  /** Deltas targeting a committed span while revisions are disabled. */
  rejectedLocked: number;
  /** Deltas from an expert the host did not dispatch. */
  rejectedExpert: number;
  /** Well-formed deltas whose calibrated weight was zero. */
  skippedZeroWeight: number;
  /** Deltas accepted but fully superseded by another delta in this round. */
  superseded: number;
  /** Valid commits dropped because they would exceed the canvas cap. */
  rejectedOversize: number;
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
  /**
   * Experts the host actually dispatched this round. A node can self-report any
   * `expert` string, so the host must pass this set to make `minSupport` real.
   */
  allowedExperts?: readonly string[];
  /** Host-stamped round; rejects a node that claims a different freshness. */
  expectedRound?: number;
  /** Host-stamped canvas version; rejects a node that did not see it. */
  expectedBaseVersion?: number;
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
    reliability: cloneReliability(options.reliability ?? {}),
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
  const reliability: ReliabilityState = cloneReliability(state.reliability);
  const allowedExperts = options.allowedExperts ? new Set(options.allowedExperts) : null;

  const stats: RoundStats = {
    round,
    received: 0,
    applied: 0,
    rejectedStale: 0,
    rejectedInvalid: 0,
    rejectedLocked: 0,
    rejectedExpert: 0,
    skippedZeroWeight: 0,
    superseded: 0,
    rejectedOversize: 0,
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

  const accepted: Array<{ delta: TheiaDelta; weight: number }> = [];
  const seen = new Set(state.seenDeltaIds);
  const list = Array.isArray(deltas) ? deltas : [];
  stats.received = list.length;

  for (const raw of list) {
    // Duplicate ids win over the stale check so redelivery stays visible in the
    // idempotency metric even after a commit bumped the canvas version.
    if (isRecord(raw) && typeof raw.id === 'string' && seen.has(raw.id)) {
      stats.duplicate += 1;
      continue;
    }
    const claimed = claimedBaseVersion(raw);
    if (claimed !== null && claimed !== baseSnapshot.version) {
      stats.rejectedStale += 1;
      continue;
    }
    if (
      options.expectedRound !== undefined &&
      isRecord(raw) &&
      Number.isInteger(raw.round) &&
      raw.round !== options.expectedRound
    ) {
      stats.rejectedStale += 1;
      continue;
    }
    let delta: TheiaDelta;
    try {
      delta = parseDelta(raw, baseSnapshot, { allowRevisions: config.allowRevisions });
    } catch (error) {
      if (error instanceof DeltaLockError && !config.allowRevisions) {
        stats.rejectedLocked += 1;
      } else {
        stats.rejectedInvalid += 1;
      }
      continue;
    }
    if (allowedExperts && !allowedExperts.has(delta.expert)) {
      stats.rejectedExpert += 1;
      continue;
    }
    if (options.expectedRound !== undefined && delta.round !== options.expectedRound) {
      stats.rejectedStale += 1;
      continue;
    }
    if (
      options.expectedBaseVersion !== undefined &&
      delta.baseVersion !== options.expectedBaseVersion
    ) {
      stats.rejectedStale += 1;
      continue;
    }
    const weight = calibratedWeight(delta, {
      round,
      decay: config.decay,
      maxWeight: config.maxWeight,
      reliability,
    });
    if (weight <= 0) {
      stats.skippedZeroWeight += 1;
      continue;
    }
    seen.add(delta.id);
    accepted.push({ delta, weight });
  }

  // One expert may send several deltas for the same span in a round. Keep only
  // its strongest candidate so a node cannot multiply weight through repeated
  // ids; the host additionally stamps `allowedExperts` to make a quorum real.
  const best = new Map<string, { weight: number; text: string; expert: string; deltaId: string }>();
  for (const { delta, weight } of accepted) {
    for (const op of delta.ops) {
      const span = spanAt(canvas, op.span[0], op.span[1]);
      if (!span || (!span.open && !config.allowRevisions)) continue;
      const key = `${delta.expert}\u0000${op.span[0]}:${op.span[1]}`;
      const previous = best.get(key);
      // Equal weight from the same expert must not depend on arrival order.
      if (
        !previous ||
        weight > previous.weight ||
        (weight === previous.weight && op.text < previous.text)
      ) {
        best.set(key, {
          weight,
          text: op.text,
          expert: delta.expert,
          deltaId: delta.id,
        });
      }
    }
  }
  const contributors = new Set<string>();
  for (const [key, entry] of best) {
    const separator = key.indexOf('\u0000');
    const spanKey = key.slice(separator + 1);
    const [start, end] = spanKey.split(':').map(Number);
    const span = spanAt(canvas, start, end);
    if (!span || !Number.isInteger(start) || !Number.isInteger(end)) continue;
    addEvidence(canvas, span, entry.text, entry.weight, entry.expert, round);
    contributors.add(entry.deltaId);
  }
  stats.applied = contributors.size;
  stats.superseded = accepted.length - contributors.size;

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

  // A near-cap canvas can only absorb so much replacement text. Drop the whole
  // commit set instead of throwing out of the reducer; the host should reserve
  // headroom before dispatch.
  const projectedLength = decisions.reduce(
    (length, decision) => length - (decision.span.end - decision.span.start) + decision.text.length,
    canvas.text.length,
  );
  if (projectedLength > MAX_CANVAS_CHARS) {
    stats.rejectedOversize = decisions.length;
    decisions.length = 0;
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
  stats.stopped = shouldStop(
    {
      round,
      openSpans: stats.openSpans,
      noCommitStreak,
      allowRevisions: config.allowRevisions,
      spanCount: nextCanvas.spans.length,
    },
    config,
  );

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
  const resolved = resolveConfig(config);
  return shouldStop(
    {
      round: state.round,
      openSpans: openSpanCount(state.canvas),
      noCommitStreak: state.noCommitStreak,
      allowRevisions: resolved.allowRevisions,
      spanCount: state.canvas.spans.length,
    },
    resolved,
  );
}

export type { CanvasState };
