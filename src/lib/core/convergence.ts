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
  /** Reject candidates that are only punctuation (e.g. a run of commas). */
  textQuality?: Partial<TextQualityConfig>;
}

export const DEFAULT_GATE: GateConfig = {
  margin: 0.05,
  minSupport: 1,
  minRounds: 1,
  cooldownRounds: 0,
  revisionBudget: 0,
  allowRevisions: false,
};

/**
 * Text-quality knobs shared by the commit gate and the stopping rule.
 *
 * Both checks are pure and deterministic: they only look at the text itself,
 * never at weights or timing, so a replay of the same round yields the same
 * result.
 */
export interface TextQualityConfig {
  /** Minimum number of alphabetic (unicode letter) tokens. */
  minAlphaTokens: number;
  /** Maximum ratio of punctuation characters to non-space characters. */
  maxPunctuationRatio: number;
}

export const DEFAULT_TEXT_QUALITY: TextQualityConfig = {
  minAlphaTokens: 1,
  maxPunctuationRatio: 0.9,
};

const ALPHA_TOKEN = /\p{L}+/gu;
const PUNCTUATION = /[\p{P}\p{S}]/u;
const SPACE = /\s/u;

/**
 * True when a candidate is degenerate: too few letters, or punctuation
 * dominating the visible characters. Underscores are canvas padding, not
 * proposed punctuation, so they are excluded from the ratio.
 */
export function isDegenerateText(text: string, config: Partial<TextQualityConfig> = {}): boolean {
  const { minAlphaTokens, maxPunctuationRatio } = { ...DEFAULT_TEXT_QUALITY, ...config };
  const alphaTokens = text.match(ALPHA_TOKEN)?.length ?? 0;
  if (alphaTokens < minAlphaTokens) return true;
  // Canvas padding is not proposed text: exclude it from both sides of the
  // ratio so a partially filled block is judged on what was actually written.
  const visible = Array.from(text).filter(
    (character) => character !== '_' && !SPACE.test(character),
  );
  if (visible.length === 0) return true;
  const punctuation = visible.filter((character) => PUNCTUATION.test(character)).length;
  return punctuation / visible.length > maxPunctuationRatio;
}

export type GateReason =
  | 'no-evidence'
  | 'degenerate'
  | 'unchanged'
  | 'locked'
  | 'cooldown'
  | 'budget'
  | 'support'
  | 'persistence'
  | 'margin'
  | 'fallback-best'
  | 'commit';

export interface GateDecision {
  commit: boolean;
  reason: GateReason;
  text: string | null;
  weight: number;
  margin: number;
  support: number;
}

export function decideSpan(
  span: SpanState,
  round: number,
  config: GateConfig & { minStopRounds?: number },
): GateDecision {
  // Never lock in punctuation-only output before MIN_ROUNDS: keeping the span
  // open lets later rounds propose real text against the same canvas.
  let { candidate, margin, support } = projectSpan(
    span,
    (text) => !isDegenerateText(text, config.textQuality),
  );
  let fallback = false;
  if (!candidate && span.open && round >= (config.minStopRounds ?? DEFAULT_STOP.minStopRounds)) {
    // Last resort: no candidate clears even the relaxed text gate. Commit the
    // best-scoring candidate once instead of silently returning an empty answer.
    // Support/persistence/cooldown still apply; only the meaningless margin
    // between rejected candidates is waived.
    const best = projectSpan(span);
    if (best.candidate) {
      candidate = best.candidate;
      margin = best.margin;
      support = best.support;
      fallback = true;
    }
  }
  const base = {
    text: candidate?.text ?? null,
    weight: candidate?.weight ?? 0,
    margin,
    support,
  };
  if (!candidate) {
    const reason = span.evidence.size > 0 ? 'degenerate' : 'no-evidence';
    return { commit: false, reason, ...base };
  }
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
  if (!fallback && margin < config.margin) return { commit: false, reason: 'margin', ...base };
  return { commit: true, reason: fallback ? 'fallback-best' : 'commit', ...base };
}

export interface StopConfig {
  /** Stop after this many consecutive rounds without a commit. */
  patience: number;
  /** Hard cap on rounds, regardless of progress. */
  maxRounds: number;
  /** No stopping rule may fire before this round, even on full agreement. */
  minStopRounds: number;
  /** Minimum alphabetic tokens in committed text before declaring completion. */
  minAlphaTokens: number;
  /** Maximum punctuation ratio in committed text before declaring completion. */
  maxPunctuationRatio: number;
}

export const DEFAULT_STOP: StopConfig = {
  patience: 3,
  maxRounds: 128,
  minStopRounds: 4,
  minAlphaTokens: 1,
  maxPunctuationRatio: 0.9,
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
  /** Concatenation of all committed span texts, used for the degeneracy gate. */
  committedText?: string;
}

export function shouldStop(input: StopInput, config: StopConfig): StopReason | null {
  // Minimum-rounds wins over every exit: an early, high-agreement no-op can
  // otherwise end the run after a single degenerate round.
  if (input.round < config.minStopRounds) return null;
  const spanCount = input.spanCount ?? 0;
  const committedSpans = spanCount - input.openSpans;
  if (input.openSpans === 0 && (input.allowRevisions !== true || spanCount === 0)) {
    if (spanCount === 0) return 'complete';
    const substantive =
      committedSpans > 0 &&
      !isDegenerateText(input.committedText ?? '', {
        minAlphaTokens: config.minAlphaTokens,
        maxPunctuationRatio: config.maxPunctuationRatio,
      });
    if (substantive) return 'complete';
    // A covered but empty/degenerate canvas is not convergence: keep running
    // until patience or the hard cap, giving later rounds a chance to improve.
  }
  if (input.noCommitStreak >= config.patience) return 'stalled';
  if (input.round >= config.maxRounds) return 'max-rounds';
  return null;
}
