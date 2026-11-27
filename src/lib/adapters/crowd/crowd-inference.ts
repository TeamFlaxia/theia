import { chunkText } from '../../core/demo.ts';
import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';
import { clampMaxSteps, isSafeTaskId, validateBaseUrl } from '../../server/security.ts';
import { combineSignals, nextPollDelay, withTimeout } from './poll.ts';
import { extractMeta, extractText, parseTaskRecord, type TaskRecordLike } from './task.ts';

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface CrowdInferenceOptions {
  baseUrl: string;
  apiKey: string;
  model?: string;
  workload?: string;
  pollIntervalMs?: number;
  maxPollIntervalMs?: number;
  timeoutMs?: number;
  replicas?: number;
  allowedHosts?: readonly string[];
  fetchImpl?: FetchLike;
}

export class CrowdUnavailableError extends Error {
  constructor(message = 'crowd_unavailable') {
    super(message);
    this.name = 'CrowdUnavailableError';
  }
}

const MAX_RESPONSE_BYTES = 128_000;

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
 * Flaxia Crowd への submit → poll アダプタ。
 *
 * - 単一の deadline（performance.now）で予算を管理する
 * - submit / poll ともに signal と timeout、リダイレクト拒否
 * - 一時的な 5xx / 429 / ネットワーク blip は deadline まで再試行
 * - ポーリングにはジッタを入れ、 thundering herd を避ける
 * - 上流レスポンスはバイト上限付きで読み、既知フィールドだけを UI へ渡す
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
    this.replicas = Number.isSafeInteger(options.replicas)
      ? Math.min(4, Math.max(1, options.replicas!))
      : 1;
    this.doFetch = options.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  private headers(): Headers {
    return new Headers({
      'content-type': 'application/json',
      authorization: `Bearer ${this.apiKey}`,
    });
  }

  private async readJson(response: Response): Promise<unknown> {
    const declared = Number(response.headers.get('content-length') ?? '0');
    if (Number.isFinite(declared) && declared > MAX_RESPONSE_BYTES) throw new CrowdUnavailableError();
    if (!response.body) return JSON.parse(await response.text());
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        size += value.byteLength;
        if (size > MAX_RESPONSE_BYTES) throw new CrowdUnavailableError();
        chunks.push(value);
      }
    } finally {
      try {
        reader.releaseLock();
      } catch {
        // already released
      }
    }
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return JSON.parse(new TextDecoder().decode(bytes));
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
          priority: 3,
        }),
        signal: timed.signal,
        redirect: 'error',
      });
      if (!response.ok) throw new CrowdUnavailableError();
      const submitted = (await this.readJson(response)) as SubmitResponse;
      const taskId = submitted.taskId ?? submitted.id;
      if (!isSafeTaskId(taskId)) throw new CrowdUnavailableError();
      return taskId;
    } catch {
      throw new CrowdUnavailableError();
    } finally {
      timed.clear();
    }
  }

  /** 1 つでも失敗したら兄弟の submit を abort し、孤立タスクを増やさない。 */
  private async submitAll(payload: Record<string, unknown>, parent: AbortSignal): Promise<string[]> {
    const internal = new AbortController();
    const combined = combineSignals(parent, internal.signal);
    try {
      return await Promise.all(
        Array.from({ length: this.replicas }, () => this.submit(payload, combined.signal)),
      );
    } catch (error) {
      internal.abort();
      throw error;
    } finally {
      combined.clear();
    }
  }

  private async watch(taskId: string, parent: AbortSignal, deadline: number): Promise<TaskRecordLike> {
    let attempt = 0;
    while (!parent.aborted) {
      const remaining = deadline - performance.now();
      if (remaining <= 0) throw new CrowdUnavailableError();
      const base = nextPollDelay(attempt, this.pollIntervalMs, this.maxPollIntervalMs);
      await sleep(Math.max(1, Math.min(base * (0.5 + Math.random()), remaining)), parent);
      if (parent.aborted) throw new CrowdUnavailableError();

      const timed = withTimeout(parent, Math.min(remaining, 30_000));
      try {
        const response = await this.doFetch(
          `${this.baseUrl}/crowd/tasks/${encodeURIComponent(taskId)}`,
          { headers: this.headers(), signal: timed.signal, redirect: 'error' },
        );
        if (!response.ok) {
          if (response.status >= 500 || response.status === 429) {
            attempt += 1;
            continue;
          }
          throw new CrowdUnavailableError();
        }
        const task = parseTaskRecord(await this.readJson(response));
        if (task.status === 'failed') throw new CrowdUnavailableError();
        if (task.status === 'done' && extractText(task.result).length > 0) return task;
        attempt += 1;
      } catch {
        if (parent.aborted || performance.now() >= deadline) throw new CrowdUnavailableError();
        attempt += 1;
      } finally {
        timed.clear();
      }
    }
    throw new CrowdUnavailableError();
  }

  private async race(taskIds: string[], parent: AbortSignal, deadline: number): Promise<TaskRecordLike> {
    const race = new AbortController();
    const combined = combineSignals(parent, race.signal);
    const timer = setTimeout(() => race.abort(), Math.max(1, deadline - performance.now()));
    try {
      const winner = await Promise.any(taskIds.map((id) => this.watch(id, combined.signal, deadline)));
      race.abort();
      return winner;
    } catch {
      throw new CrowdUnavailableError();
    } finally {
      clearTimeout(timer);
      combined.clear();
    }
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    const deadline = performance.now() + this.timeoutMs;
    const model = request.model ?? this.model;
    const payload = {
      messages: request.messages,
      model,
      phase: 'generate',
      steps: 8,
      maxNewTokens: 128,
      maxSteps: clampMaxSteps(request.maxSteps),
    };

    let taskIds: string[];
    try {
      taskIds = await this.submitAll(payload, signal);
    } catch (error) {
      if (signal.aborted) return;
      throw error;
    }
    if (signal.aborted) return;

    let task: TaskRecordLike;
    try {
      task = await this.race(taskIds, signal, deadline);
    } catch (error) {
      if (signal.aborted) return;
      throw error;
    }
    if (signal.aborted) return;

    const text = extractText(task.result);
    yield { type: 'meta', meta: extractMeta(task.result, model) };

    let tokens = 0;
    for (const chunk of chunkText(text)) {
      if (signal.aborted) return;
      yield { type: 'token', token: chunk };
      tokens += 1;
    }
    if (signal.aborted) return;
    yield { type: 'done', usage: { steps: clampMaxSteps(request.maxSteps) ?? 8, tokens } };
  }
}

function positiveOr(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
}
