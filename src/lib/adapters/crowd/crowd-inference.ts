import { buildSwarmMeta, chunkText } from '../../core/demo.ts';
import type { ChatRequest, StreamEvent, SwarmMeta } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';

export interface CrowdInferenceOptions {
  /** Crowd orchestrator root, e.g. https://crowd.flaxia.app */
  baseUrl: string;
  apiKey: string;
  model?: string;
  /** 新しい dLLM workload。未実装の間はフォールバックする。 */
  workload?: string;
  pollIntervalMs?: number;
  timeoutMs?: number;
}

export class CrowdUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CrowdUnavailableError';
  }
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0 || signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      'abort',
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });
}

function normalizeBaseUrl(raw: string): string {
  let base = raw.trim().replace(/\/+$/, '');
  if (base.endsWith('/crowd')) base = base.slice(0, -'/crowd'.length);
  return base;
}

interface SubmitResponse {
  taskId?: string;
  id?: string;
}

interface TaskRecordLike {
  id?: string;
  status?: string;
  error?: string;
  result?: unknown;
}

function extractText(result: unknown): string {
  if (typeof result === 'string') return result;
  if (!result || typeof result !== 'object') return '';
  const record = result as Record<string, unknown>;
  if (typeof record.text === 'string') return record.text;
  if (typeof record.output === 'string') return record.output;
  if (Array.isArray(record.tokens) && record.tokens.every((t) => typeof t === 'string')) {
    return (record.tokens as string[]).join('');
  }
  const message = record.message;
  if (message && typeof message === 'object') {
    const content = (message as Record<string, unknown>).content;
    if (typeof content === 'string') return content;
  }
  return JSON.stringify(result);
}

function extractSwarm(result: unknown, model: string): SwarmMeta {
  const fallback = buildSwarmMeta({ model });
  if (result && typeof result === 'object') {
    const swarm = (result as Record<string, unknown>).swarm;
    if (swarm && typeof swarm === 'object') {
      return { ...fallback, ...(swarm as Partial<SwarmMeta>), engine: 'crowd' };
    }
  }
  return {
    ...fallback,
    engine: 'crowd',
    notice: 'Crowd から応答を受け取りました（アンサンブル統計は未提供）。',
  };
}

/**
 * Flaxia Crowd の orchestrator に dLLM タスクを投入する推論アダプタ。
 *
 * v1 は submit → poll で最終テキストを受け取り、クライアント側にチャンクで
 * 流す。真のトークンストリーミング（WebSocket subscribe）は `theia-inference`
 * workload の実装と同時に差し替える。
 */
export class CrowdInference implements InferencePort {
  readonly mode = 'crowd' as const;
  readonly model: string;
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly workload: string;
  private readonly pollIntervalMs: number;
  private readonly timeoutMs: number;

  constructor(options: CrowdInferenceOptions) {
    this.baseUrl = normalizeBaseUrl(options.baseUrl);
    this.apiKey = options.apiKey;
    this.model = options.model ?? 'qwen-dlm-4b';
    this.workload = options.workload ?? 'theia-inference';
    this.pollIntervalMs = options.pollIntervalMs ?? 600;
    this.timeoutMs = options.timeoutMs ?? 120_000;
  }

  private headers(): HeadersInit {
    return {
      'content-type': 'application/json',
      authorization: `Bearer ${this.apiKey}`,
    };
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    let submitted: SubmitResponse;
    try {
      const response = await fetch(`${this.baseUrl}/crowd/tasks`, {
        method: 'POST',
        headers: this.headers(),
        body: JSON.stringify({
          workload: this.workload,
          payload: {
            messages: request.messages,
            model: request.model ?? this.model,
            phase: 'generate',
            // The node's generate loop reads steps per 32-token chunk and a
            // separate response budget; maxSteps is the UI's denoise budget.
            steps: 8,
            maxNewTokens: 128,
            maxSteps: request.maxSteps,
          },
          timeoutMs: this.timeoutMs,
          priority: 2,
        }),
      });
      if (!response.ok) {
        const detail = await response.text().catch(() => '');
        throw new CrowdUnavailableError(
          `Crowd submit failed (${response.status})${detail ? `: ${detail.slice(0, 200)}` : ''}`,
        );
      }
      submitted = (await response.json()) as SubmitResponse;
    } catch (error) {
      if (error instanceof CrowdUnavailableError) throw error;
      throw new CrowdUnavailableError(
        `Crowd に接続できません: ${error instanceof Error ? error.message : String(error)}`,
      );
    }

    const taskId = submitted.taskId ?? submitted.id;
    if (!taskId) throw new CrowdUnavailableError('Crowd が taskId を返しませんでした。');

    const startedAt = Date.now();
    let task: TaskRecordLike | null = null;

    while (!signal.aborted) {
      if (Date.now() - startedAt > this.timeoutMs) {
        throw new CrowdUnavailableError('Crowd タスクがタイムアウトしました。');
      }
      await sleep(this.pollIntervalMs, signal);
      if (signal.aborted) return;

      const response = await fetch(`${this.baseUrl}/crowd/tasks/${encodeURIComponent(taskId)}`, {
        headers: this.headers(),
        signal,
      });
      if (!response.ok) {
        throw new CrowdUnavailableError(`Crowd task poll failed (${response.status}).`);
      }
      task = (await response.json()) as TaskRecordLike;

      if (task.status === 'failed') {
        throw new CrowdUnavailableError(task.error ?? 'Crowd タスクが失敗しました。');
      }
      if (task.status === 'done') break;
    }

    if (!task || task.status !== 'done') {
      throw new CrowdUnavailableError('Crowd タスクが完了しませんでした。');
    }

    const text = extractText(task.result);
    const meta = extractSwarm(task.result, this.model);
    yield { type: 'meta', meta };

    const chunks = chunkText(text);
    for (const chunk of chunks) {
      if (signal.aborted) return;
      yield { type: 'token', token: chunk };
    }
    yield { type: 'done', usage: { steps: request.maxSteps ?? 128, tokens: chunks.length } };
  }
}
