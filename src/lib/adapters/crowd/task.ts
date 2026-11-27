import type { MergeRule, SwarmMeta, SwarmNode, SwarmNodeStatus } from '../../core/types.ts';

const TASK_STATUSES = ['pending', 'assigning', 'processing', 'done', 'failed'] as const;
const NODE_STATUSES: readonly SwarmNodeStatus[] = ['idle', 'denoising', 'committed', 'dropped'];
const RULES: readonly MergeRule[] = ['confidence-count', 'logit-mean', 'probability-mean', 'poe'];

const MAX_RESULT_BYTES = 128_000;
const MAX_REASON_CHARS = 200;
const MAX_TEXT_CHARS = 64_000;
const MAX_NODES = 64;
const MAX_STEPS = 64;
const encoder = new TextEncoder();

export interface TaskRecordLike {
  id?: string;
  status: string;
  error?: string;
  result?: unknown;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

function clampInt(value: unknown, min: number, max: number, fallback: number): number {
  return Math.floor(clampNumber(value, min, max, fallback));
}

/** 上流レスポンスを検証し、既知の形に正規化する。 */
export function parseTaskRecord(raw: unknown): TaskRecordLike {
  if (!isRecord(raw)) throw new Error('invalid_task');
  const status = typeof raw.status === 'string' ? raw.status : '';
  if (!TASK_STATUSES.includes(status as (typeof TASK_STATUSES)[number]))
    throw new Error('invalid_task');
  if (raw.result !== undefined) {
    let encoded: string;
    try {
      encoded = JSON.stringify(raw.result);
    } catch {
      throw new Error('invalid_task');
    }
    if (encoder.encode(encoded).byteLength > MAX_RESULT_BYTES) throw new Error('invalid_task');
  }
  return {
    id: typeof raw.id === 'string' ? raw.id : undefined,
    status,
    error: typeof raw.error === 'string' ? raw.error.slice(0, MAX_REASON_CHARS) : undefined,
    result: raw.result,
  };
}

/** 完了テキストを取り出す。未知の形は固定文字列に落とし、上流の任意フィールドを出さない。 */
export function extractText(result: unknown): string {
  if (typeof result === 'string') return result.slice(0, MAX_TEXT_CHARS);
  if (!isRecord(result)) return '';
  if (typeof result.output === 'string') return result.output.slice(0, MAX_TEXT_CHARS);
  if (typeof result.text === 'string') return result.text.slice(0, MAX_TEXT_CHARS);
  if (Array.isArray(result.tokens) && result.tokens.every((token) => typeof token === 'string')) {
    return (result.tokens as string[]).join('').slice(0, MAX_TEXT_CHARS);
  }
  const message = result.message;
  if (isRecord(message) && typeof message.content === 'string') {
    return message.content.slice(0, MAX_TEXT_CHARS);
  }
  return '';
}

/** 旧 `result.swarm` 由来の任意オブジェクトをそのまま UI へ流さない。 */
export function extractMeta(result: unknown, model: string): SwarmMeta {
  const meta = fallbackMeta(model);
  if (!isRecord(result)) return meta;
  // SDK 0.8.0 は result.swarm を返さない。新しい result フィールドを優先する。
  const source = isRecord(result.swarm)
    ? result.swarm
    : {
        paths: result.expertCount,
        nodes: result.nodes,
        steps: result.steps,
        merge: { rule: result.mergeRule },
      };
  if (!isRecord(source)) return meta;

  const paths = clampInt(source.paths, 1, 64, 1);
  const nodesRaw = Array.isArray(source.nodes) ? source.nodes.slice(0, MAX_NODES) : [];
  const usedIds = new Set<string>();
  const nodes: SwarmNode[] = nodesRaw.filter(isRecord).map((node, index) => {
    const baseId =
      typeof node.id === 'string' && node.id.length > 0
        ? node.id.slice(0, 64)
        : typeof node.nodeId === 'string' && node.nodeId.length > 0
          ? node.nodeId.slice(0, 64)
          : `node-${index + 1}`;
    // 64 文字ちょうどの id に suffix を付けると 64 文字に切り詰められて
    // 元に戻り無限ループするため、最初から余白を確保する。
    const stem = baseId.slice(0, 58);
    let id = baseId;
    let suffix = 2;
    while (usedIds.has(id)) id = `${stem}-${suffix++}`;
    usedIds.add(id);
    return {
      id,
      label: typeof node.label === 'string' ? node.label.slice(0, 64) : `node-${index + 1}`,
      region: typeof node.region === 'string' ? node.region.slice(0, 16) : undefined,
      weight: clampNumber(node.weight, 0, 1, 1 / Math.max(1, nodesRaw.length)),
      confidence: clampNumber(node.confidence, 0, 1, 0.5),
      status: NODE_STATUSES.includes(node.status as SwarmNodeStatus)
        ? (node.status as SwarmNodeStatus)
        : 'idle',
      latencyMs: clampInt(node.latencyMs, 0, 600_000, 0),
    };
  });
  const mergeRaw = isRecord(source.merge) ? source.merge : {};
  const rule = RULES.includes(mergeRaw.rule as MergeRule)
    ? (mergeRaw.rule as MergeRule)
    : 'confidence-count';
  const stepsRaw = Array.isArray(mergeRaw.steps) ? mergeRaw.steps.slice(0, MAX_STEPS) : [];
  const steps = stepsRaw.filter(isRecord).map((step, index) => ({
    step: clampInt(step.step, 0, 1_000_000, index + 1),
    totalSteps: clampInt(step.totalSteps, 1, 1_000_000, Math.max(1, stepsRaw.length)),
    committed: clampInt(step.committed, 0, 1_000_000, 0),
    masked: clampInt(step.masked, 0, 1_000_000, 0),
    confidence: clampNumber(step.confidence, 0, 1, 0.5),
    activeNodes: clampInt(step.activeNodes, 0, MAX_NODES, 0),
  }));

  return {
    ...meta,
    notice: undefined,
    paths,
    nodes: nodes.length > 0 ? nodes : meta.nodes,
    merge: {
      rule,
      temperature: clampNumber(mergeRaw.temperature, 0, 2, 0.6),
      strength: clampNumber(mergeRaw.strength, 0, 256, 64),
      steps: steps.length > 0 ? steps : meta.merge.steps.slice(0, 1),
    },
  };
}

function fallbackMeta(model: string): SwarmMeta {
  return {
    engine: 'crowd',
    model,
    paths: 1,
    nodes: [],
    merge: { rule: 'confidence-count', temperature: 0.6, strength: 64, steps: [] },
    notice: 'Crowd responded, but no ensemble statistics were provided.',
  };
}
