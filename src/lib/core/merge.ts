/**
 * 拡散言語モデルの分布マージ。
 *
 * Theia の研究上の核心は「複数 path（場合によっては微調整違いの Expert）が
 * 出力するトークン分布を、非同期・自信度重み付きで重ね合わせる」こと。
 * ここでは Self-Repulsive Sampling の count penalty を含む 4 つの規則を、
 * プラットフォーム非依存の純関数として実装する。
 *
 * 参照:
 *   - Self-Repulsive Sampling for Diffusion Language Models (arXiv:2609.39560)
 *   - PoE-Bridge (arXiv:2606.08048)
 */

import type { MergeRule } from './types.ts';

export interface TokenLogits {
  [token: string]: number;
}

export interface PathProposal {
  pathId: string;
  /** 0..1。未指定なら 1。 */
  confidence?: number;
  /** 他ノードより遅れて届いた場合の step 遅延。 */
  ageSteps?: number;
  /** confidence に掛ける明示的な重み（Expert の gating など）。 */
  weight?: number;
  logits: TokenLogits;
}

export interface MergeConfig {
  rule?: MergeRule;
  /** softmax 温度。 */
  temperature?: number;
  /** Self-Repulsion の strength λ（confidence-count のとき使う）。 */
  strength?: number;
  /** 1 step あたりの stale 減衰率（0..1）。 */
  decay?: number;
  /** 返すトークン数。 */
  maxTokens?: number;
}

export interface MergedToken {
  token: string;
  score: number;
}

const EPS = 1e-12;
const DEFAULT_TEMPERATURE = 1;
const DEFAULT_STRENGTH = 64;
const DEFAULT_DECAY = 0.85;
const DEFAULT_MAX_TOKENS = 5;

export function softmax(logits: number[], temperature = DEFAULT_TEMPERATURE): number[] {
  if (logits.length === 0) return [];
  const t = Math.max(temperature, 1e-6);
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp((v - max) / t));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(sum) || sum <= 0) {
    return logits.map(() => 1 / logits.length);
  }
  return exps.map((v) => v / sum);
}

/** 遅れて届いた path の寄与を指数的に減衰させる。 */
export function staleWeight(ageSteps = 0, decay = DEFAULT_DECAY): number {
  const age = Math.max(0, ageSteps);
  return Math.min(Math.max(decay, 0), 1) ** age;
}

/** One expert's per-position block proposal, aligned by token index. */
export interface TokenBlockProposal {
  expert: string;
  /** Decoded token for each position; a shorter block simply ends early. */
  tokens: readonly string[];
  /** Probability of the token at the same position. */
  probabilities: readonly number[];
  confidence: number;
  /** Beta posterior mean for this expert (0..1). */
  reliability: number;
  /** Rounds between the proposal and the canvas snapshot. */
  ageSteps: number;
}

export interface TokenBlockMergeConfig {
  /** Per-round decay applied to a stale expert. */
  decay?: number;
  /** Self-Repulsion count penalty in probability space. */
  repulsion?: number;
}

export interface MergedTokenBlock {
  tokens: string[];
  probabilities: number[];
  /** Geometric mean of the selected token probabilities. */
  confidence: number;
  /** Distinct experts whose token survived at least one position. */
  contributors: string[];
}

const DEFAULT_REPULSION = 0.01;

/**
 * Merge per-position token distributions with `confidence × reliability × decay^age`
 * weights. A Self-Repulsion count penalty discourages a token that every expert
 * proposed, so correlated experts cannot silently multiply their evidence.
 *
 * Ties are broken by code-unit order, which makes the merge independent of the
 * order in which expert tasks happened to finish.
 */
export function mergeTokenBlock(
  proposals: readonly TokenBlockProposal[],
  config: TokenBlockMergeConfig = {},
): MergedTokenBlock {
  const empty: MergedTokenBlock = {
    tokens: [],
    probabilities: [],
    confidence: 0,
    contributors: [],
  };
  if (proposals.length === 0) return empty;

  const decay = clampValue(config.decay ?? DEFAULT_DECAY, 0, 1);
  const repulsion = Math.max(0, config.repulsion ?? DEFAULT_REPULSION);
  const ordered = [...proposals].sort((a, b) =>
    a.expert < b.expert ? -1 : a.expert > b.expert ? 1 : 0,
  );
  const weights = ordered.map((proposal) => {
    const confidence = clampValue(proposal.confidence, 0, 1);
    const reliability = clampValue(proposal.reliability, 0, 1);
    return confidence * reliability * staleWeight(proposal.ageSteps, decay);
  });
  const positions = Math.max(
    0,
    ...ordered.map((proposal) => Math.min(proposal.tokens.length, proposal.probabilities.length)),
  );

  const tokens: string[] = [];
  const probabilities: number[] = [];
  const contributors = new Set<string>();
  for (let position = 0; position < positions; position += 1) {
    const scores = new Map<string, { score: number; count: number }>();
    let weightSum = 0;
    for (let index = 0; index < ordered.length; index += 1) {
      const proposal = ordered[index];
      const weight = weights[index];
      if (weight <= 0 || position >= proposal.tokens.length) continue;
      const token = proposal.tokens[position];
      if (!token) continue;
      const probability = clampValue(proposal.probabilities[position], 0, 1);
      weightSum += weight;
      const entry = scores.get(token) ?? { score: 0, count: 0 };
      entry.score += weight * probability;
      entry.count += 1;
      scores.set(token, entry);
    }
    if (weightSum <= 0 || scores.size === 0) continue;

    let best: string | null = null;
    let bestScore = Number.NEGATIVE_INFINITY;
    for (const [token, entry] of scores) {
      // count is the number of experts that chose this token at this position.
      const score =
        entry.score / weightSum - (repulsion * entry.count) / Math.max(scores.size - 1, 1);
      if (score > bestScore || (score === bestScore && (best === null || token < best))) {
        best = token;
        bestScore = score;
      }
    }
    if (best === null) continue;
    const selected = scores.get(best)!;
    tokens.push(best);
    probabilities.push(clampValue(selected.score / weightSum, 0, 1));
    for (let index = 0; index < ordered.length; index += 1) {
      const proposal = ordered[index];
      if (weights[index] > 0 && proposal.tokens[position] === best) {
        contributors.add(proposal.expert);
      }
    }
  }

  if (tokens.length === 0) return empty;
  const logSum = probabilities.reduce(
    (sum, probability) => sum + Math.log(Math.max(probability, EPS)),
    0,
  );
  return {
    tokens,
    probabilities,
    confidence: Math.exp(logSum / probabilities.length),
    contributors: [...contributors].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)),
  };
}

function clampValue(value: number, min: number, max: number): number {
  return Number.isFinite(value) ? Math.min(Math.max(value, min), max) : min;
}

function argmax(logits: TokenLogits): string | null {
  let best: string | null = null;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (const [token, value] of Object.entries(logits)) {
    if (value > bestValue) {
      best = token;
      bestValue = value;
    }
  }
  return best;
}

function weightedProbabilityMean(
  proposals: PathProposal[],
  weights: number[],
  temperature: number,
): Map<string, number> {
  const tokens = new Set<string>();
  for (const proposal of proposals) {
    for (const token of Object.keys(proposal.logits)) tokens.add(token);
  }

  const out = new Map<string, number>();
  for (const token of tokens) out.set(token, 0);

  let weightSum = 0;
  for (let i = 0; i < proposals.length; i += 1) {
    const proposal = proposals[i];
    const tokensForPath = Object.keys(proposal.logits);
    const probabilities = softmax(
      tokensForPath.map((token) => proposal.logits[token]),
      temperature,
    );
    const weight = weights[i];
    weightSum += weight;
    for (let j = 0; j < tokensForPath.length; j += 1) {
      const token = tokensForPath[j];
      out.set(token, (out.get(token) ?? 0) + weight * probabilities[j]);
    }
  }

  if (weightSum > 0) {
    for (const [token, value] of out) out.set(token, value / weightSum);
  }
  return out;
}

function weightedLogitMean(proposals: PathProposal[], weights: number[]): Map<string, number> {
  const tokens = new Set<string>();
  for (const proposal of proposals) {
    for (const token of Object.keys(proposal.logits)) tokens.add(token);
  }
  const out = new Map<string, number>();
  for (const token of tokens) out.set(token, 0);

  let weightSum = 0;
  for (let i = 0; i < proposals.length; i += 1) {
    const weight = weights[i];
    weightSum += weight;
    for (const [token, value] of Object.entries(proposals[i].logits)) {
      out.set(token, (out.get(token) ?? 0) + weight * value);
    }
  }
  if (weightSum > 0) {
    for (const [token, value] of out) out.set(token, value / weightSum);
  }
  return out;
}

function weightedProductOfExperts(
  proposals: PathProposal[],
  weights: number[],
  temperature: number,
): Map<string, number> {
  const tokens = new Set<string>();
  for (const proposal of proposals) {
    for (const token of Object.keys(proposal.logits)) tokens.add(token);
  }
  const out = new Map<string, number>();
  for (const token of tokens) out.set(token, 0);

  let weightSum = 0;
  for (let i = 0; i < proposals.length; i += 1) {
    const tokensForPath = Object.keys(proposals[i].logits);
    const probabilities = softmax(
      tokensForPath.map((token) => proposals[i].logits[token]),
      temperature,
    );
    const weight = weights[i];
    weightSum += weight;
    for (let j = 0; j < tokensForPath.length; j += 1) {
      const token = tokensForPath[j];
      out.set(token, (out.get(token) ?? 0) + weight * Math.log(probabilities[j] + EPS));
    }
  }

  // 重み付き幾何平均に戻す（スコアとして比較しやすくする）。
  for (const [token, value] of out) {
    out.set(token, Math.exp(weightSum > 0 ? value / weightSum : value));
  }
  return out;
}

function tallyCommitments(proposals: PathProposal[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const proposal of proposals) {
    const token = argmax(proposal.logits);
    if (token === null) continue;
    counts.set(token, (counts.get(token) ?? 0) + 1);
  }
  return counts;
}

/**
 * proposals を 1 つの分布にマージする。
 *
 * - `confidence-count`: 確率平均から Self-Repulsion の count penalty を引く。
 * - `logit-mean`: logit の重み付き平均。
 * - `probability-mean`: 確率の重み付き平均。
 * - `poe`: 重み付き Product-of-Experts（幾何平均）。
 */
export function mergeProposals(proposals: PathProposal[], config: MergeConfig = {}): MergedToken[] {
  const rule = config.rule ?? 'confidence-count';
  const temperature = config.temperature ?? DEFAULT_TEMPERATURE;
  const decay = config.decay ?? DEFAULT_DECAY;
  const strength = config.strength ?? DEFAULT_STRENGTH;
  const maxTokens = Math.max(1, config.maxTokens ?? DEFAULT_MAX_TOKENS);

  if (proposals.length === 0) return [];

  const weights = proposals.map((proposal) => {
    const confidence =
      typeof proposal.confidence === 'number' && Number.isFinite(proposal.confidence)
        ? Math.min(Math.max(proposal.confidence, 0), 1)
        : 1;
    const explicit =
      typeof proposal.weight === 'number' && Number.isFinite(proposal.weight)
        ? Math.max(proposal.weight, 0)
        : 1;
    return confidence * explicit * staleWeight(proposal.ageSteps ?? 0, decay);
  });

  let scores: Map<string, number>;

  switch (rule) {
    case 'logit-mean':
      scores = weightedLogitMean(proposals, weights);
      break;
    case 'probability-mean':
      scores = weightedProbabilityMean(proposals, weights, temperature);
      break;
    case 'poe':
      scores = weightedProductOfExperts(proposals, weights, temperature);
      break;
    case 'confidence-count':
    default: {
      scores = weightedProbabilityMean(proposals, weights, temperature);
      const counts = tallyCommitments(proposals);
      const gate = strength / Math.max(proposals.length - 1, 1);
      for (const [token, count] of counts) {
        scores.set(token, (scores.get(token) ?? 0) - gate * count);
      }
      break;
    }
  }

  return [...scores.entries()]
    .map(([token, score]) => ({ token, score }))
    .sort((a, b) => b.score - a.score || a.token.localeCompare(b.token))
    .slice(0, maxTokens);
}

/** 分布を確率に正規化する（表示・検証用）。 */
export function normalizeScores(tokens: MergedToken[]): MergedToken[] {
  if (tokens.length === 0) return [];
  const min = Math.min(...tokens.map((t) => t.score));
  const shifted = tokens.map((t) => ({ token: t.token, score: t.score - min + EPS }));
  const sum = shifted.reduce((acc, t) => acc + t.score, 0);
  return shifted.map((t) => ({ token: t.token, score: t.score / sum }));
}
