/**
 * Delta validation and normalization.
 *
 * Deltas arrive from Crowd nodes, so every field is untrusted. The host only
 * accepts `replace` operations that target an open span of the canvas snapshot
 * the node was given; anything else is dropped instead of being applied.
 *
 * v1 is deliberately `replace`-only. Insert/delete need stable span ids and
 * Levenshtein alignment (the LLaDA2.2 style edit primitives) and are a later
 * protocol version.
 */

import type { TheiaCanvas, TheiaCanvasSpan, TheiaDelta, TheiaEditOp } from './types.ts';

export const MAX_DELTA_OPS = 8;
export const MAX_DELTA_TEXT_CHARS = 512;
export const MAX_DELTA_TOKEN_PROBS = 512;
export const MAX_EXPERT_ID_CHARS = 64;
export const MAX_DELTA_ID_CHARS = 128;

export class DeltaError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'DeltaError';
  }
}

/** A well-formed op that targets a span already committed by the host. */
export class DeltaLockError extends DeltaError {
  constructor(message: string) {
    super(message);
    this.name = 'DeltaLockError';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isIntegerInRange(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
}

function nonEmptyString(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= max;
}

function findEditableSpan(
  canvas: TheiaCanvas,
  start: number,
  end: number,
  allowRevisions: boolean,
): TheiaCanvasSpan | null {
  for (const span of canvas.spans) {
    if (span.start === start && span.end === end && (span.open || allowRevisions)) return span;
  }
  return null;
}

function parseOp(
  value: unknown,
  canvas: TheiaCanvas,
  allowRevisions: boolean,
  expectedTokenCount?: number,
): TheiaEditOp {
  if (!isRecord(value)) throw new DeltaError('op must be an object');
  if (value.kind !== 'replace') throw new DeltaError('v1 only accepts replace ops');
  if (!Array.isArray(value.span) || value.span.length !== 2) {
    throw new DeltaError('op.span must be [start, end]');
  }
  const [start, end] = value.span;
  if (
    !isIntegerInRange(start, 0, canvas.text.length) ||
    !isIntegerInRange(end, 0, canvas.text.length)
  ) {
    throw new DeltaError('op.span is outside the canvas');
  }
  if (start >= end) throw new DeltaError('op.span must be non-empty');
  if (
    typeof value.text !== 'string' ||
    value.text.length === 0 ||
    value.text.length > MAX_DELTA_TEXT_CHARS
  ) {
    throw new DeltaError(`op.text must be a string of 1..${MAX_DELTA_TEXT_CHARS} chars`);
  }
  if (!findEditableSpan(canvas, start, end, allowRevisions)) {
    const committed = canvas.spans.some(
      (span) => span.start === start && span.end === end && !span.open,
    );
    if (committed && !allowRevisions) {
      throw new DeltaLockError('op.span is already committed');
    }
    throw new DeltaError('op.span does not match an editable span');
  }
  const op: TheiaEditOp = { kind: 'replace', span: [start, end], text: value.text };
  if (expectedTokenCount !== undefined && value.tokenProbs === undefined) {
    throw new DeltaError('op.tokenProbs is required');
  }
  if (value.tokenProbs !== undefined) {
    if (!Array.isArray(value.tokenProbs) || value.tokenProbs.length > MAX_DELTA_TOKEN_PROBS) {
      throw new DeltaError('op.tokenProbs is invalid');
    }
    if (expectedTokenCount !== undefined && value.tokenProbs.length !== expectedTokenCount) {
      // SPEC T1: tokenProbs.length === the token count of the block (32).
      throw new DeltaError('op.tokenProbs length does not match the block size');
    }
    for (const probability of value.tokenProbs) {
      if (!isFiniteNumber(probability) || probability < 0 || probability > 1) {
        throw new DeltaError('op.tokenProbs must hold values in [0, 1]');
      }
    }
    op.tokenProbs = value.tokenProbs as number[];
  }
  return op;
}

/**
 * Validate one untrusted delta against the snapshot it claims to be based on.
 *
 * Throws {@link DeltaError} for malformed input; stale-version handling stays in
 * the reducer so it can be counted separately from malformed proposals.
 */
export function parseDelta(
  value: unknown,
  canvas: TheiaCanvas,
  options: { allowRevisions?: boolean; expectedTokenCount?: number } = {},
): TheiaDelta {
  const allowRevisions = options.allowRevisions === true;
  if (!isRecord(value)) throw new DeltaError('delta must be an object');
  if (!nonEmptyString(value.id, MAX_DELTA_ID_CHARS)) throw new DeltaError('delta.id is invalid');
  if (!nonEmptyString(value.expert, MAX_EXPERT_ID_CHARS)) {
    throw new DeltaError('delta.expert is invalid');
  }
  if (value.expert.includes('\0')) {
    throw new DeltaError('delta.expert must not contain NUL');
  }
  if (!isIntegerInRange(value.baseVersion, 0, Number.MAX_SAFE_INTEGER)) {
    throw new DeltaError('delta.baseVersion is invalid');
  }
  if (!isIntegerInRange(value.round, 0, Number.MAX_SAFE_INTEGER)) {
    throw new DeltaError('delta.round is invalid');
  }
  if (!isFiniteNumber(value.confidence) || value.confidence < 0 || value.confidence > 1) {
    throw new DeltaError('delta.confidence must be in [0, 1]');
  }
  if (value.entropy !== undefined && !isFiniteNumber(value.entropy)) {
    throw new DeltaError('delta.entropy must be finite');
  }
  if (value.ageRounds !== undefined && !isFiniteNumber(value.ageRounds)) {
    throw new DeltaError('delta.ageRounds must be finite');
  }
  if (!Array.isArray(value.ops) || value.ops.length === 0 || value.ops.length > MAX_DELTA_OPS) {
    throw new DeltaError(`delta.ops must hold 1..${MAX_DELTA_OPS} ops`);
  }

  const spans = new Set<string>();
  const ops: TheiaEditOp[] = [];
  for (const raw of value.ops) {
    const op = parseOp(raw, canvas, allowRevisions, options.expectedTokenCount);
    const key = `${op.span[0]}:${op.span[1]}`;
    if (spans.has(key)) throw new DeltaError('delta targets the same span twice');
    spans.add(key);
    ops.push(op);
  }

  const delta: TheiaDelta = {
    id: value.id,
    expert: value.expert,
    baseVersion: value.baseVersion,
    round: value.round,
    ops,
    confidence: value.confidence,
  };
  if (value.entropy !== undefined) delta.entropy = value.entropy as number;
  if (value.ageRounds !== undefined) delta.ageRounds = value.ageRounds as number;
  return delta;
}

/**
 * Confidence derived from per-token probabilities when the node supplies them.
 *
 * The geometric mean penalises one very unlikely token inside an otherwise
 * confident replacement, which is closer to the joint probability of the span
 * than an arithmetic mean would be.
 */
export function deltaTokenProbability(delta: TheiaDelta): number | null {
  const probs: number[] = [];
  for (const op of delta.ops) {
    if (!op.tokenProbs || op.tokenProbs.length === 0) continue;
    probs.push(...op.tokenProbs);
  }
  if (probs.length === 0) return null;
  let logSum = 0;
  for (const p of probs) logSum += Math.log(Math.max(p, 1e-12));
  return Math.exp(logSum / probs.length);
}

/** Self-reported confidence, adjusted by per-token probabilities when present. */
export function deltaConfidence(delta: TheiaDelta): number {
  const tokenProbability = deltaTokenProbability(delta);
  if (tokenProbability === null) return delta.confidence;
  return Math.min(delta.confidence, tokenProbability);
}
