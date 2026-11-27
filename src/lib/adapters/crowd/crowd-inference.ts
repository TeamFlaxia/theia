import { chunkText } from '../../core/demo.ts';
import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';
import { clampMaxSteps, isSafeTaskId, validateBaseUrl } from '../../server/security.ts';
import { combineSignals, nextPollDelay, withTimeout } from './poll.ts';
import { extractMeta, extractText, parseTaskRecord, type TaskRecordLike } from './task.ts';

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface CrowdInferenceOptions {
  /** Crowd orchestrator root, e.g. https://crowd.flaxia.app */
  baseUrl: string;
  apiKey: string;
  model?: string;
  workload?: string;
  /** 最初のポーリング間隔（低レイテンシ開始）。 */
  pollIntervalMs?: number;
  maxPollIntervalMs?: number;
  timeoutMs?: number;
  /** 同じタスクを多个ワーカーへ出し、最初の成功を採る（テールレイテンシ対策）。 */
  replicas?: number;
  allowedHosts?: readonly string[];
  /** テスト用の fetch 注入。本番は Web 標準の fetch。 */
  fetchImpl?: FetchLike;
}

export class CrowdUnavailableError extends Error {
  constructor(message = 'crowd_unavailable') {
    super(message);
    this.name = 'CrowdUnavailableError';
  }
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0 || signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      signal.removeEventListener('abort', onAbort);
      resolve();
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

interface SubmitResponse {
  taskId?: string;
  id?: string;
}

/**
 * Flaxia Crowd の orchestrator に dLLM タスクを投入する推論アダプタ。
 *
 * - submit / poll の両方に期限と abort を付ける（ハングしたソケットを残さない）
 * - ポーリングは 25ms から始めて指数バックオフ（中央キュー待ちを短縮）
 * - 任意の replica 数で同じタスクを出し、最初の完了を採用（テールレイテンシ対策）
 * - 上流レスポンスは検証・正規化し、任意フィールドを UI へ流さない
 */
export class CrowdInference implements InferencePort {
  readonly mode = 'crowd' as const;
  readonly model: string;
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly workload: string;
  private readonly pollIntervalMs: number;
  private readonly maxPollIntervalMs: number;
  private readonly timeoutMs: number;
  private readonly replicas: number;
  private readonly doFetch: FetchLike;

  constructor(options: CrowdInferenceOptions) {
    this.baseUrl = validateBaseUrl(options.baseUrl, options.allowedHosts);
    this.apiKey = options.apiKey;
    this.model = options.model ?? 'qwen-dlm-4b';
    this.workload = options.workload ?? 'theia-inference';
    this.pollIntervalMs = positiveOr(options.pollIntervalMs, 25);
    this.maxPollIntervalMs = Math.max(this.pollIntervalMs, positiveOr(options.maxPollIntervalMs, 600));
    this.timeoutMs = positiveOr(options.timeoutMs, 120_000);
    this.replicas = Math.min(4, Math.max(1, Math.floor(options.replicas ?? 1)));
    this.doFetch = options.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  private headers(): Headers {
    return new Headers({
      'content-type': 'application/json',
      authorization: `Bearer ${this.apiKey}`,
    });
  }

  private async submit(payload: Record<string, unknown>, parent: AbortSignal): Promise<string> {
    const timed = withTimeout(parent, Math.min(this.timeoutMs, 30_000));
    try {
      const response = await this.doFetch(`${this.baseUrl}/crowd/tasks`, {
        method: 'POST',
        headers: this.headers(),
        body: JSON.stringify({
          workload: this.workload,
          payload,
          timeoutMs: this.timeoutMs,
          priority: 3, // interactive
        }),
        signal: timed.signal,
        redirect: 'error',
      });
      if (!response.ok) throw new CrowdUnavailableError();
      const submitted = (await response.json()) as SubmitResponse;
      const taskId = submitted.taskId ?? submitted.id;
      if (!isSafeTaskId(taskId)) throw new CrowdUnavailableError();
      return taskId;
    } catch {
      throw new CrowdUnavailableError();
    } finally {
      timed.clear();
    }
  }

  private async watch(taskId: string, parent: AbortSignal): Promise<TaskRecordLike> {
    const startedAt = Date.now();
    let attempt = 0;
    while (!parent.aborted) {
      if (Date.now() - startedAt > this.timeoutMs) throw new CrowdUnavailableError();
      await sleep(nextPollDelay(attempt, this.pollIntervalMs, this.maxPollIntervalMs), parent);
      if (parent.aborted) throw new CrowdUnavailableError();

      const timed = withTimeout(parent, Math.min(this.timeoutMs, 30_000));
      try {
        const response = await this.doFetch(
          `${this.baseUrl}/crowd/tasks/${encodeURIComponent(taskId)}`,
          { headers: this.headers(), signal: timed.signal, redirect: 'error' },
        );
        if (!response.ok) throw new CrowdUnavailableError();
        const task = parseTaskRecord(await response.json());
        if (task.status === 'failed') throw new CrowdUnavailableError();
        if (task.status === 'done') return task;
        attempt += 1;
      } catch {
        throw new CrowdUnavailableError();
      } finally {
        timed.clear();
      }
    }
    throw new CrowdUnavailableError();
  }

  private async race(taskIds: string[], parent: AbortSignal): Promise<TaskRecordLike> {
    const race = new AbortController();
    const combined = combineSignals(parent, race.signal);
    try {
      const winner = await Promise.any(taskIds.map((id) => this.watch(id, combined.signal)));
      race.abort(); // 負け.task のポーリングを止める
      return winner;
    } catch {
      throw new CrowdUnavailableError();
    } finally {
      combined.clear();
    }
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    const payload = {
      messages: request.messages,
      model: request.model ?? this.model,
      phase: 'generate',
      // The node's generate loop reads steps per 32-token chunk and a separate
      // response budget; maxSteps is the UI's denoise budget.
      steps: 8,
      maxNewTokens: 128,
      maxSteps: clampMaxSteps(request.maxSteps),
    };

    const taskIds = await Promise.all(
      Array.from({ length: this.replicas }, () => this.submit(payload, signal)),
    );
    let task: TaskRecordLike;
    try {
      task = await this.race(taskIds, signal);
    } catch (error) {
      if (signal.aborted) return;
      throw error;
    }
    if (signal.aborted) return;

    const text = extractText(task.result);
    yield { type: 'meta', meta: extractMeta(task.result, this.model) };

    const chunks = chunkText(text);
    let tokens = 0;
    for (const chunk of chunks) {
      if (signal.aborted) return;
      yield { type: 'token', token: chunk };
      tokens += 1;
    }
    yield { type: 'done', usage: { steps: clampMaxSteps(request.maxSteps) ?? 8, tokens } };
  }
}

function positiveOr(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
}
