/**
 * The shared canvas: text plus span slots and their evidence.
 *
 * The host is the only writer. Deltas add weight to candidate texts for a span;
 * the committed text is a deterministic projection of that evidence. Evidence
 * summing is commutative and delta ids are idempotent, so retries and reordered
 * arrivals produce the same canvas without a consensus round.
 */

import type { TheiaCanvas, TheiaSpan } from './types.ts';

export interface Candidate {
  text: string;
  weight: number;
  experts: Set<string>;
  firstRound: number;
  lastRound: number;
}

export interface SpanState {
  id: string;
  start: number;
  end: number;
  committed: string;
  open: boolean;
  evidence: Map<string, Candidate>;
  /** Every expert that ever proposed for this span (for agreement). */
  experts: Set<string>;
  revisionCount: number;
  cooldownUntil: number;
  /** Distinct experts that supported the committed text at commit time. */
  committedSupport: number;
}

export interface CanvasState {
  version: number;
  text: string;
  spans: SpanState[];
}

/** Host 側の安全網。Crowd SDK / node executor の実効上限は 16,000 文字。 */
export const MAX_CANVAS_CHARS = 64_000;
export const MAX_WIRE_CANVAS_CHARS = 16_000;
/** Mirrors MAX_THEIA_SPANS in the Crowd SDK. */
export const MAX_CANVAS_SPANS = 512;
/** Mirrors the SDK's span-id bound. */
export const MAX_SPAN_ID_CHARS = 64;

export class CanvasError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CanvasError';
  }
}

function assertSpans(text: string, spans: readonly TheiaSpan[]): void {
  const ids = new Set<string>();
  let cursor = 0;
  for (const span of spans) {
    if (!span.id || span.id.length > MAX_SPAN_ID_CHARS || ids.has(span.id)) {
      throw new CanvasError(`empty, duplicate, or oversized span id: ${span.id}`);
    }
    ids.add(span.id);
    if (!Number.isInteger(span.start) || !Number.isInteger(span.end)) {
      throw new CanvasError(`span ${span.id} has non-integer offsets`);
    }
    if (span.start < cursor || span.start >= span.end || span.end > text.length) {
      throw new CanvasError(`span ${span.id} is out of bounds or overlapping`);
    }
    cursor = span.end;
  }
}

export function createCanvas(text: string, spans: readonly TheiaSpan[]): CanvasState {
  if (text.length > MAX_CANVAS_CHARS) {
    throw new CanvasError(`canvas text exceeds ${MAX_CANVAS_CHARS} characters`);
  }
  if (spans.length > MAX_CANVAS_SPANS) {
    throw new CanvasError(`canvas exceeds ${MAX_CANVAS_SPANS} spans`);
  }
  assertSpans(text, spans);
  return {
    version: 0,
    text,
    spans: spans.map((span) => ({
      id: span.id,
      start: span.start,
      end: span.end,
      committed: '',
      open: true,
      evidence: new Map(),
      experts: new Set(),
      revisionCount: 0,
      cooldownUntil: 0,
      committedSupport: 0,
    })),
  };
}

export function cloneCanvas(canvas: CanvasState): CanvasState {
  return {
    version: canvas.version,
    text: canvas.text,
    spans: canvas.spans.map((span) => ({
      ...span,
      evidence: new Map(
        [...span.evidence.entries()].map(([text, candidate]) => [
          text,
          { ...candidate, experts: new Set(candidate.experts) },
        ]),
      ),
      experts: new Set(span.experts),
    })),
  };
}

export function snapshot(canvas: CanvasState): TheiaCanvas {
  return {
    version: canvas.version,
    text: canvas.text,
    spans: canvas.spans.map((span) => ({
      id: span.id,
      start: span.start,
      end: span.end,
      open: span.open,
    })),
  };
}

export function addEvidence(
  canvas: CanvasState,
  span: SpanState,
  text: string,
  weight: number,
  expert: string,
  round: number,
): void {
  if (!Number.isFinite(weight) || weight <= 0) return;
  const candidate = span.evidence.get(text) ?? {
    text,
    weight: 0,
    experts: new Set<string>(),
    firstRound: round,
    lastRound: round,
  };
  candidate.weight += weight;
  candidate.experts.add(expert);
  candidate.firstRound = Math.min(candidate.firstRound, round);
  candidate.lastRound = Math.max(candidate.lastRound, round);
  span.evidence.set(text, candidate);
  span.experts.add(expert);
}

/** Exponential forgetting so a stale candidate cannot accumulate forever. */
export function decayEvidence(canvas: CanvasState, factor: number): void {
  const f = Math.min(Math.max(factor, 0), 1);
  if (f >= 1) return;
  for (const span of canvas.spans) {
    for (const [text, candidate] of span.evidence) {
      candidate.weight *= f;
      if (candidate.weight < 1e-6) span.evidence.delete(text);
    }
  }
}

export interface Projection {
  candidate: Candidate | null;
  /** Top weight minus the runner-up weight. */
  margin: number;
  support: number;
}

function compareCandidates(a: Candidate, b: Candidate): number {
  if (b.weight !== a.weight) return b.weight - a.weight;
  if (b.experts.size !== a.experts.size) return b.experts.size - a.experts.size;
  if (a.firstRound !== b.firstRound) return a.firstRound - b.firstRound;
  // Code-unit order is locale-independent and total; localeCompare can return
  // 0 for distinct strings and falls back to insertion order.
  return a.text < b.text ? -1 : a.text > b.text ? 1 : 0;
}

/**
 * Deterministic projection of one span's evidence.
 *
 * An optional `accept` predicate lets a caller (e.g. the commit gate) skip
 * unacceptable candidates; the margin is then measured against the best
 * acceptable runner-up.
 */
export function projectSpan(span: SpanState, accept?: (text: string) => boolean): Projection {
  const candidates = [...span.evidence.values()]
    .filter((candidate) => !accept || accept(candidate.text))
    .sort(compareCandidates);
  const top = candidates[0] ?? null;
  const second = candidates[1];
  return {
    candidate: top,
    margin: top ? top.weight - (second?.weight ?? 0) : 0,
    support: top?.experts.size ?? 0,
  };
}

export function spanAt(canvas: CanvasState, start: number, end: number): SpanState | null {
  for (const span of canvas.spans) {
    if (span.start === start && span.end === end) return span;
  }
  return null;
}

export interface CommitDecision {
  span: SpanState;
  text: string;
  candidate: Candidate;
  round: number;
  margin: number;
  support: number;
}

/**
 * Apply committed replacements in one pass.
 *
 * Replacements may change a span's length, so every later span is re-based in
 * the same walk. This keeps span ids stable across rounds; deltas from an older
 * base version are rejected by the reducer before they reach this function.
 */
export function commitSpans(
  canvas: CanvasState,
  decisions: readonly CommitDecision[],
  options: { keepOpen?: boolean } = {},
): CanvasState {
  if (decisions.length === 0) return canvas;
  const byId = new Map(decisions.map((decision) => [decision.span.id, decision]));
  let text = '';
  let cursor = 0;
  const spans: SpanState[] = [];

  for (const span of canvas.spans) {
    text += canvas.text.slice(cursor, span.start);
    const decision = byId.get(span.id);
    const replacement = decision ? decision.text : canvas.text.slice(span.start, span.end);
    const start = text.length;
    text += replacement;
    const end = text.length;
    const committed = decision ? decision.text : span.committed;
    // Internal-test alpha: a committed slot may stay open so later rounds in
    // the same request receive an editable snapshot and keep proposing. The
    // text/version still advance; only the open flag is retained.
    const open = decision ? options.keepOpen === true : span.open;
    const revisionCount = decision ? (span.open ? 0 : span.revisionCount + 1) : span.revisionCount;
    // Keep only the winning candidate so a later revision is judged against the
    // current text, not against the pre-commit pool.
    const evidence = decision
      ? new Map([[decision.text, { ...decision.candidate, lastRound: decision.round }]])
      : span.evidence;
    const committedSupport = decision ? decision.candidate.experts.size : span.committedSupport;
    spans.push({
      ...span,
      start,
      end,
      committed,
      open,
      evidence,
      revisionCount,
      cooldownUntil: decision ? decision.round + 1 : span.cooldownUntil,
      committedSupport,
    });
    cursor = span.end;
  }

  text += canvas.text.slice(cursor);
  if (text.length > MAX_CANVAS_CHARS) {
    throw new CanvasError(`committed canvas exceeds ${MAX_CANVAS_CHARS} characters`);
  }
  return { version: canvas.version + 1, text, spans };
}

export function coverage(canvas: CanvasState): number {
  if (canvas.spans.length === 0) return 1;
  const committed = canvas.spans.filter((span) => !span.open).length;
  return committed / canvas.spans.length;
}

export function openSpanCount(canvas: CanvasState): number {
  return canvas.spans.filter((span) => span.open).length;
}

/**
 * Mean support fraction of the leading candidate per span.
 *
 * 1 means every expert that touched a span agreed on its top candidate; it is a
 * diversity/consensus signal for the UI, not a correctness score.
 */
export function agreement(canvas: CanvasState): number {
  let total = 0;
  let counted = 0;
  for (const span of canvas.spans) {
    if (span.experts.size === 0) continue;
    // Committed evidence decays (so revisions remain possible); use the support
    // stored at commit time instead of the current weight.
    const support = span.open
      ? (projectSpan(span).candidate?.experts.size ?? 0)
      : span.committedSupport;
    total += support / span.experts.size;
    counted += 1;
  }
  return counted === 0 ? 0 : total / counted;
}
