/**
 * Commit log と、オフタイム学習ジョブへ渡す JSON の射影。
 *
 * 推論パスは `append()` だけを行う。ES / SFT / GRPO の JSON を作る関数は
 * 純粋関数で、CLI (`scripts/offline-train.mjs`) からだけ呼ばれる。
 * **推論中にモデルを更新したり学習ジョブを起動したりしない。**
 *
 * `TrainingLogPort` は同期の append / readAll だけを持つ小さな境界なので、
 * 本番では KV / D1 / 外部 store を実装して差し替えられる。
 */

import type { CommitRecord, RoundStats } from '../core/ensemble.ts';
import type { TheiaCanvas, TheiaEditOp } from '../core/types.ts';

/** 1 コミット（= 1 span の確定）につき 1 レコード。prompt 全文は保存しない。 */
export interface CommitLogEntry {
  round: number;
  /** reduce 前の canvas version。 */
  canvasVersion: number;
  expert: string;
  confidence: number;
  tokenProbs: number[];
  ops: TheiaEditOp[];
  committedText: string;
  margin: number;
  support: number;
  received: number;
  agreement: number;
  latencyMs: number;
  /** epoch ms。 */
  timestamp: number;
  conversationId?: string;
}

export interface TrainingLogPort {
  append(entry: CommitLogEntry): void;
  readAll(): readonly CommitLogEntry[];
}

const DEFAULT_MAX_ENTRIES = 10_000;
const MAX_PROBS = 256;
const MAX_EXPERT_CHARS = 64;

function finite(value: unknown, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function rounded(value: number): number {
  return Number(finite(value).toFixed(6));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readProbs(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  return value
    .slice(0, MAX_PROBS)
    .filter((item): item is number => typeof item === 'number' && Number.isFinite(item));
}

/** 既知フィールドだけをコピーする。任意の span / text は絞り込みにも使う。 */
function readOp(
  value: unknown,
  span?: readonly [number, number],
  text?: string,
): TheiaEditOp | null {
  if (!isRecord(value) || value.kind !== 'replace' || !Array.isArray(value.span)) return null;
  if (value.span.length !== 2) return null;
  const start = finite(value.span[0]);
  const end = finite(value.span[1]);
  const opText = typeof value.text === 'string' ? value.text : '';
  if (span && (start !== span[0] || end !== span[1])) return null;
  if (text !== undefined && opText !== text) return null;
  return {
    kind: 'replace',
    span: [start, end],
    text: opText,
    ...(value.tokenProbs ? { tokenProbs: readProbs(value.tokenProbs) } : {}),
  };
}

function cloneEntry(entry: CommitLogEntry): CommitLogEntry {
  const copy: CommitLogEntry = {
    round: finite(entry.round),
    canvasVersion: finite(entry.canvasVersion),
    expert: typeof entry.expert === 'string' ? entry.expert.slice(0, MAX_EXPERT_CHARS) : 'base',
    confidence: finite(entry.confidence),
    tokenProbs: readProbs(entry.tokenProbs),
    ops: Array.isArray(entry.ops)
      ? entry.ops.map((op) => readOp(op)).filter((op): op is TheiaEditOp => op !== null)
      : [],
    committedText: typeof entry.committedText === 'string' ? entry.committedText : '',
    margin: finite(entry.margin),
    support: finite(entry.support),
    received: finite(entry.received),
    agreement: finite(entry.agreement),
    latencyMs: finite(entry.latencyMs),
    timestamp: finite(entry.timestamp),
  };
  return typeof entry.conversationId === 'string'
    ? { ...copy, conversationId: entry.conversationId.slice(0, 128) }
    : copy;
}

/**
 * プロセス内だけの実装。Worker / サーバー再起動で消えるため、永続化が必要なら
 * `TrainingLogPort` を実装した外部 store を `createDeps` に注入する。
 */
export function createInMemoryTrainingLog(limit = DEFAULT_MAX_ENTRIES): TrainingLogPort {
  const max = Number.isFinite(limit) ? Math.max(1, Math.floor(limit)) : DEFAULT_MAX_ENTRIES;
  let entries: CommitLogEntry[] = [];
  return {
    append(entry) {
      entries = [...entries, cloneEntry(entry)].slice(-max);
    },
    readAll() {
      return entries.map(cloneEntry);
    },
  };
}

export interface RoundLogInput {
  commits: readonly CommitRecord[];
  stats: RoundStats;
  /** reduce 前の canvas snapshot（span 位置と version の参照）。 */
  canvas: TheiaCanvas;
  /** 省略時は canvas.version。 */
  canvasVersion?: number;
  /** この round で受け取った未信頼の delta。winner の証拠だけを取り出す。 */
  deltas?: readonly unknown[];
  latencyMs?: number;
  timestamp?: number;
  conversationId?: string;
}

interface WinningDelta {
  expert: string;
  confidence: number;
  ops: TheiaEditOp[];
}

/** 勝者テキストに一致する op だけを、既知フィールドだけコピーして読む。 */
function winningDelta(
  deltas: readonly unknown[],
  span: readonly [number, number],
  text: string,
): WinningDelta | null {
  let best: WinningDelta | null = null;
  for (const raw of deltas) {
    if (!isRecord(raw) || typeof raw.expert !== 'string' || !Array.isArray(raw.ops)) continue;
    const ops = raw.ops
      .map((candidate) => readOp(candidate, span, text))
      .filter((op): op is TheiaEditOp => op !== null);
    if (ops.length === 0) continue;
    const found: WinningDelta = {
      expert: raw.expert.slice(0, MAX_EXPERT_CHARS) || 'base',
      confidence: finite(raw.confidence),
      ops,
    };
    if (
      !best ||
      found.confidence > best.confidence ||
      (found.confidence === best.confidence && found.expert < best.expert)
    ) {
      best = found;
    }
  }
  return best;
}

/** `CommitRecord` + `RoundStats` をログ用の平坦なレコードへ変換する純関数。 */
export function entriesFromRound(input: RoundLogInput): CommitLogEntry[] {
  const deltas = input.deltas ?? [];
  const timestamp = finite(input.timestamp, Date.now());
  return input.commits.map((commit) => {
    const span = input.canvas.spans.find((candidate) => candidate.id === commit.spanId);
    const offsets: [number, number] = span ? [span.start, span.end] : [0, 0];
    const winner = winningDelta(deltas, offsets, commit.text);
    const entry: CommitLogEntry = {
      round: finite(input.stats.round),
      canvasVersion: finite(input.canvasVersion, input.canvas.version),
      expert: winner?.expert ?? 'base',
      confidence: winner?.confidence ?? 0,
      tokenProbs: winner?.ops[0]?.tokenProbs ? [...winner.ops[0].tokenProbs] : [],
      ops: winner ? winner.ops : [{ kind: 'replace', span: offsets, text: commit.text }],
      committedText: commit.text,
      margin: finite(commit.margin),
      support: finite(commit.expertSupport),
      received: finite(input.stats.received),
      agreement: finite(input.stats.agreement),
      latencyMs: finite(input.latencyMs),
      timestamp,
    };
    return input.conversationId
      ? { ...entry, conversationId: input.conversationId.slice(0, 128) }
      : entry;
  });
}

/**
 * 報酬は `margin * support` という**推測（heuristic）**である。
 * host の commit 決定を疑似ラベルとして使うだけなので、真の報酬は
 * オフライン評価（canary の commit 生存率など）で要校正。
 */
export function rewardOf(entry: CommitLogEntry): number {
  const reward = finite(entry.margin) * finite(entry.support);
  return Number.isFinite(reward) ? rounded(reward) : 0;
}

export interface EsSample {
  expert: string;
  committedText: string;
  confidence: number;
  margin: number;
  support: number;
  reward: number;
}

export interface EsRound {
  alpha: number;
  samples: EsSample[];
}

export function toEsRound(entries: readonly CommitLogEntry[], alpha: number): EsRound {
  return {
    alpha: finite(alpha),
    samples: entries.map((entry) => ({
      expert: entry.expert,
      committedText: entry.committedText,
      confidence: finite(entry.confidence),
      margin: finite(entry.margin),
      support: finite(entry.support),
      reward: rewardOf(entry),
    })),
  };
}

export interface SftSample {
  expert: string;
  text: string;
  weight: number;
  tokenProbs: number[];
  ops: TheiaEditOp[];
  conversationId?: string;
}

export interface SftRound {
  task: 'sft';
  lr: number;
  /** 呼び出し側が渡すキャッシュ活性。 */
  x: number;
  samples: SftSample[];
}

export function toSftRound(entries: readonly CommitLogEntry[], lr: number, x: number): SftRound {
  return {
    task: 'sft',
    lr: finite(lr),
    x: finite(x),
    samples: entries
      .filter((entry) => entry.committedText.length > 0)
      .map((entry) => ({
        expert: entry.expert,
        text: entry.committedText,
        weight: rounded(finite(entry.confidence) * finite(entry.margin) * finite(entry.support)),
        tokenProbs: readProbs(entry.tokenProbs),
        ops: cloneEntry(entry).ops,
        ...(entry.conversationId ? { conversationId: entry.conversationId } : {}),
      })),
  };
}

export interface GrpoSample {
  expert: string;
  text: string;
  reward: number;
  /** グループ内平均からの差（報酬は上記の推測）。 */
  advantage: number;
}

export interface GrpoRound {
  task: 'grpo';
  lr: number;
  /** 呼び出し側が渡すキャッシュ活性。 */
  x: number;
  groupSize: number;
  groups: Array<{ conversationId: string; samples: GrpoSample[] }>;
}

/**
 * conversationId 単位でグループを作り、各グループ内で報酬を平均除去する。
 * `groupSize` は 1 グループあたりの最大サンプル数（超过分は末尾から捨てる）。
 */
export function toGrpoRound(
  entries: readonly CommitLogEntry[],
  lr: number,
  x: number,
  groupSize = 4,
): GrpoRound {
  const max = Number.isFinite(groupSize) ? Math.max(1, Math.floor(groupSize)) : 4;
  const groups = new Map<string, CommitLogEntry[]>();
  for (const entry of entries) {
    const key = entry.conversationId || 'global';
    const bucket = groups.get(key);
    if (bucket) {
      if (bucket.length < max) bucket.push(entry);
    } else {
      groups.set(key, [entry]);
    }
  }
  return {
    task: 'grpo',
    lr: finite(lr),
    x: finite(x),
    groupSize: max,
    groups: [...groups].map(([conversationId, bucket]) => {
      const rewards = bucket.map(rewardOf);
      const mean = rewards.reduce((sum, reward) => sum + reward, 0) / rewards.length;
      return {
        conversationId,
        samples: bucket.map((entry, index) => ({
          expert: entry.expert,
          text: entry.committedText,
          reward: rewards[index],
          advantage: rounded(rewards[index] - mean),
        })),
      };
    }),
  };
}
