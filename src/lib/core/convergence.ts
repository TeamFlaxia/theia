/**
 * Commit gating and stopping rules.
 *
 * Confidence alone is not a safe commit signal: a transient top-1 can be locked
 * in, and with multiple experts a plain argmax oscillates. The gate therefore
 * requires a margin, distinct support, persistence across rounds, a cooldown and
 * a revision budget. Revisions are off by default, which makes v1 commit-once
 * and therefore trivially convergent; v1.5 enables them with the same knobs.
 */

import { projectSpan, type SpanState } from './canvas.ts';

export interface GateConfig {
  /** Minimum top-1 minus runner-up evidence weight. */
  margin: number;
  /** Minimum number of distinct experts supporting the top candidate. */
  minSupport: number;
  /** Number of rounds the top candidate must exist for. */
  minRounds: number;
  /** Rounds to wait after a commit before the span may be revised. */
  cooldownRounds: number;
  /** Maximum revisions per span (ignored when revisions are disabled). */
  revisionBudget: number;
  /** Whether a committed span may be replaced again. */
  allowRevisions: boolean;
}

export const DEFAULT_GATE: GateConfig = {
  margin: 0.05,
  minSupport: 1,
  minRounds: 1,
  cooldownRounds: 0,
  revisionBudget: 0,
  allowRevisions: false,
};

export type GateReason =
  | 'no-evidence'
  | 'unchanged'
  | 'locked'
  | 'cooldown'
  | 'budget'
  | 'support'
  | 'persistence'
  | 'margin'
  | 'commit';

export interface GateDecision {
  commit: boolean;
  reason: GateReason;
  text: string | null;
  weight: number;
  margin: number;
  support: number;
}

export function decideSpan(span: SpanState, round: number, config: GateConfig): GateDecision {
  const { candidate, margin, support } = projectSpan(span);
  const base = {
    text: candidate?.text ?? null,
    weight: candidate?.weight ?? 0,
    margin,
    support,
  };
  if (!candidate) return { commit: false, reason: 'no-evidence', ...base };
  // A converged span is "unchanged" even when revisions are enabled; reporting
  // budget/cooldown here would hide that nothing is being revised.
  if (candidate.text === span.committed) return { commit: false, reason: 'unchanged', ...base };
  if (!span.open) {
    if (!config.allowRevisions) return { commit: false, reason: 'locked', ...base };
    if (span.revisionCount >= config.revisionBudget) {
      return { commit: false, reason: 'budget', ...base };
    }
    if (round < span.cooldownUntil + config.cooldownRounds) {
      return { commit: false, reason: 'cooldown', ...base };
    }
  }
  if (support < config.minSupport) return { commit: false, reason: 'support', ...base };
  if (round - candidate.firstRound + 1 < config.minRounds) {
    return { commit: false, reason: 'persistence', ...base };
  }
  if (margin < config.margin) return { commit: false, reason: 'margin', ...base };
  return { commit: true, reason: 'commit', ...base };
}

export interface StopConfig {
  /** Stop after this many consecutive rounds without a commit. */
  patience: number;
  /** Hard cap on rounds, regardless of progress. */
  maxRounds: number;
}

export const DEFAULT_STOP: StopConfig = {
  patience: 3,
  maxRounds: 128,
};

export type StopReason = 'complete' | 'stalled' | 'max-rounds';

export interface StopInput {
  round: number;
  openSpans: number;
  noCommitStreak: number;
  /**
   * With revisions enabled, a covered canvas is not final: the host may still
   * spend its revision budget. Stop on patience/max rounds instead.
   */
  allowRevisions?: boolean;
  /** Total span slots; a zero-span canvas is complete even with revisions on. */
  spanCount?: number;
}

export function shouldStop(input: StopInput, config: StopConfig): StopReason | null {
  if (input.openSpans === 0 && (input.allowRevisions !== true || input.spanCount === 0)) {
    return 'complete';
  }
  if (input.noCommitStreak >= config.patience) return 'stalled';
  if (input.round >= config.maxRounds) return 'max-rounds';
  return null;
}
