/**
 * Confidence calibration for the ensemble.
 *
 * A model's self-reported confidence is a poor weight on its own: fine-tuned
 * LoRA experts are often over-confident and correlated with each other. The host
 * therefore multiplies three cheap signals that need no judge:
 *
 *   weight = p(token) × reliability(expert) × freshness(round) × stability
 *
 * `reliability` is a Beta posterior over how often an expert's winning proposal
 * survived a commit, which is the supervision the "no arbitration" design would
 * otherwise lack.
 */

import { deltaConfidence } from './delta.ts';
import type { TheiaDelta } from './types.ts';

export interface Reliability {
  alpha: number;
  beta: number;
}

export type ReliabilityState = Record<string, Reliability>;

export interface ConfidenceContext {
  /** Current round, used for freshness decay. */
  round: number;
  /** Per-round decay applied to a proposal's age. 0..1. */
  decay: number;
  /** Hard cap on one delta's evidence weight. */
  maxWeight: number;
  reliability: ReliabilityState;
  /** Optional per-expert stability multiplier (default 1). */
  stability?: Record<string, number>;
}

const DEFAULT_RELIABILITY: Reliability = { alpha: 1, beta: 1 };
const MAX_OBSERVATIONS = 64;

function ownReliability(state: ReliabilityState, expert: string): Reliability | undefined {
  // `state[expert]` would resolve names such as `__proto__` to the prototype.
  return Object.hasOwn(state, expert) ? state[expert] : undefined;
}

export function reliabilityOf(state: ReliabilityState, expert: string): number {
  const entry = ownReliability(state, expert) ?? DEFAULT_RELIABILITY;
  return entry.alpha / (entry.alpha + entry.beta);
}

/**
 * Record whether an expert's proposal survived a commit.
 *
 * The posterior is capped so an expert that was right early cannot lock the
 * ensemble forever: this is a running estimate, not a global ranking.
 */
export function recordOutcome(state: ReliabilityState, expert: string, survived: boolean): void {
  const entry = { ...(ownReliability(state, expert) ?? DEFAULT_RELIABILITY) };
  if (survived) entry.alpha += 1;
  else entry.beta += 1;
  const total = entry.alpha + entry.beta;
  if (total > MAX_OBSERVATIONS) {
    const scale = MAX_OBSERVATIONS / total;
    entry.alpha *= scale;
    entry.beta *= scale;
  }
  // Assignment would invoke the `__proto__` setter on a normal object.
  Object.defineProperty(state, expert, {
    value: entry,
    enumerable: true,
    configurable: true,
    writable: true,
  });
}

/** Null-prototype copy so caller-supplied maps cannot pollute a prototype. */
export function cloneReliability(state: ReliabilityState): ReliabilityState {
  const out: ReliabilityState = Object.create(null) as ReliabilityState;
  for (const [expert, entry] of Object.entries(state)) {
    Object.defineProperty(out, expert, {
      value: { ...entry },
      enumerable: true,
      configurable: true,
      writable: true,
    });
  }
  return out;
}

export function calibratedWeight(delta: TheiaDelta, ctx: ConfidenceContext): number {
  const probability = deltaConfidence(delta);
  const reliability = reliabilityOf(ctx.reliability, delta.expert);
  const age = Math.max(0, ctx.round - delta.round, delta.ageRounds ?? 0);
  const freshness = clamp(ctx.decay, 0, 1) ** age;
  const stability =
    ctx.stability && Object.hasOwn(ctx.stability, delta.expert) ? ctx.stability[delta.expert] : 1;
  const weight = probability * reliability * freshness * stability;
  if (!Number.isFinite(weight) || weight <= 0) return 0;
  return Math.min(weight, ctx.maxWeight);
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}
