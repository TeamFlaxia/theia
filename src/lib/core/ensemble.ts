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
  type SpanState,
  snapshot,
  spanAt,
} from './canvas.ts';
import {
  calibratedWeight,
  cloneReliability,
  type ReliabilityState,
  recordOutcome,
  reliabilityOf,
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
import { mergeTokenBlock, type TokenBlockProposal } from './merge.ts';
import type { TheiaDelta, TheiaSpan } from './types.ts';

export interface EnsembleConfig extends GateConfig, StopConfig {
  /** Per-round evidence decay. 0..1. */
  decay: number;
  /** Hard cap on one delta's evidence weight. */
  maxWeight: number;
  /**
   * Internal-test alpha: keep a committed span open so later rounds of the
   * same request can revise it. Default false preserves v1 commit-once
   * behaviour. This is a local host flag; the delta wire format is unchanged.
   */
  keepSpansOpen?: boolean;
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
  /** Dispatched tasks whose poll failed this round (host-observed). */
  pollFailures: number;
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
  /** Set only when a commit used the last-resort fallback, never on a normal commit. */
  commitReason?: GateReason;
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
  /** Number of dispatched tasks whose poll failed; recorded for observability. */
  pollFailures?: number;
  /** Node deltas must carry exactly this many token probabilities (SPEC T1). */
  expectedTokenCount?: number;
  /**
   * Merge accepted per-token proposals across experts into one block per span
   * before applying the commit gates. Without it, raw op texts compete as-is.
   */
  merge?: { repulsion?: number };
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

interface MergedBlock {
  span: SpanState;
  text: string;
  proposals: Array<{ expert: string; deltaId: string; weight: number }>;
}

/**
 * Reduce the accepted per-token proposals to one deterministic block per span.
 * Each expert contributes at most one proposal, so a node cannot multiply its
 * weight by repeating ids or text.
 */
function mergeAcceptedBlocks(
  accepted: readonly { delta: TheiaDelta; weight: number }[],
  canvas: CanvasState,
  config: EnsembleConfig,
  reliability: ReliabilityState,
  round: number,
  repulsion: number | undefined,
): MergedBlock[] {
  const bySpan = new Map<
    string,
    { span: SpanState; best: Map<string, { delta: TheiaDelta; weight: number }> }
  >();
  for (const entry of accepted) {
    for (const op of entry.delta.ops) {
      if (!op.tokenProbs || op.tokenProbs.length === 0) continue;
      const span = spanAt(canvas, op.span[0], op.span[1]);
      if (!span || (!span.open && !config.allowRevisions)) continue;
      const key = `${op.span[0]}:${op.span[1]}`;
      let group = bySpan.get(key);
      if (!group) {
        group = { span, best: new Map() };
        bySpan.set(key, group);
      }
      const previous = group.best.get(entry.delta.expert);
      if (
        !previous ||
        entry.weight > previous.weight ||
        (entry.weight === previous.weight && entry.delta.id < previous.delta.id)
      ) {
        group.best.set(entry.delta.expert, entry);
      }
    }
  }

  const merged: MergedBlock[] = [];
  for (const group of bySpan.values()) {
    const entries = [...group.best.entries()].sort((a, b) =>
      a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0,
    );
    const proposals: TokenBlockProposal[] = [];
    for (const [expert, entry] of entries) {
      const op = entry.delta.ops.find(
        (candidate) =>
          candidate.span[0] === group.span.start &&
          candidate.span[1] === group.span.end &&
          !!candidate.tokenProbs,
      );
      if (!op?.tokenProbs) continue;
      proposals.push({
        expert,
        tokens: Array.from(op.text),
        probabilities: op.tokenProbs,
        confidence: entry.delta.confidence,
        reliability: reliabilityOf(reliability, expert),
        ageSteps: Math.max(0, round - entry.delta.round, entry.delta.ageRounds ?? 0),
      });
    }
    const block = mergeTokenBlock(proposals, { decay: config.decay, repulsion });
    if (block.tokens.length === 0) continue;
    const byId = new Map(entries.map(([expert, entry]) => [expert, entry]));
    merged.push({
      span: group.span,
      text: block.tokens.join(''),
      proposals: block.contributors.flatMap((expert) => {
        const entry = byId.get(expert);
        return entry ? [{ expert, deltaId: entry.delta.id, weight: entry.weight }] : [];
      }),
    });
  }
  return merged;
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
    pollFailures: options.pollFailures ?? 0,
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
      delta = parseDelta(raw, baseSnapshot, {
        allowRevisions: config.allowRevisions,
        expectedTokenCount: options.expectedTokenCount,
      });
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

  const contributors = new Set<string>();
  if (options.merge) {
    for (const block of mergeAcceptedBlocks(
      accepted,
      canvas,
      config,
      reliability,
      round,
      options.merge.repulsion,
    )) {
      for (const proposal of block.proposals) {
        addEvidence(canvas, block.span, block.text, proposal.weight, proposal.expert, round);
        contributors.add(proposal.deltaId);
      }
    }
  } else {
    // One expert may send several deltas for the same span in a round. Keep only
    // its strongest candidate so a node cannot multiply weight through repeated
    // ids; the host additionally stamps `allowedExperts` to make a quorum real.
    const best = new Map<
      string,
      { weight: number; text: string; expert: string; deltaId: string }
    >();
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
    for (const [key, entry] of best) {
      const separator = key.indexOf('\u0000');
      const spanKey = key.slice(separator + 1);
      const [start, end] = spanKey.split(':').map(Number);
      const span = spanAt(canvas, start, end);
      if (!span || !Number.isInteger(start) || !Number.isInteger(end)) continue;
      addEvidence(canvas, span, entry.text, entry.weight, entry.expert, round);
      contributors.add(entry.deltaId);
    }
  }
  stats.applied = contributors.size;
  stats.superseded = accepted.length - contributors.size;

  const decisions: CommitDecision[] = [];
  let fallbackCommitted = false;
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
    if (decision.reason === 'fallback-best') fallbackCommitted = true;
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

  // Surface the fallback in stats/meta so an answer produced by the last-resort
  // path is transparent instead of looking like an ordinary converged commit.
  if (fallbackCommitted && decisions.length > 0) {
    stats.commitReason = 'fallback-best';
  }

  for (const decision of decisions) {
    const committedCandidate = decision.candidate;
    for (const expert of decision.span.experts) {
      recordOutcome(reliability, expert, committedCandidate.experts.has(expert));
    }
  }

  const nextCanvas = commitSpans(canvas, decisions, {
    keepOpen: config.keepSpansOpen === true,
  });
  stats.commits = decisions.length;
  stats.churn = stats.revisions;
  stats.openSpans = openSpanCount(nextCanvas);
  // A span that received committed text counts as committed even when it stays
  // open for revision (internal-test alpha), so the wire meta keeps reporting
  // the same "committed" number as the commit-once path.
  stats.committedSpans = nextCanvas.spans.filter((span) => span.committed.length > 0).length;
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
      committedText: committedTextOf(nextCanvas),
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

/** Only committed text counts toward convergence; the prompt is not generated. */
function committedTextOf(canvas: CanvasState): string {
  return canvas.spans
    .filter((span) => !span.open)
    .map((span) => span.committed)
    .join('');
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
      committedText: committedTextOf(state.canvas),
    },
    resolved,
  );
}

export type { CanvasState };
