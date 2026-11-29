import { chunkText } from '../../core/demo.ts';
import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';
import { clampMaxSteps, isSafeTaskId, validateBaseUrl } from '../../server/security.ts';
import { combineSignals, nextPollDelay, withTimeout } from './poll.ts';
import { CrowdSubscription } from './subscribe.ts';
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
  /** 最初のイベント（=Crowd 応答）までの予算。超えたら error イベントで失敗する。 */
  firstEventTimeoutMs?: number;
  /** subscribeToken が返ったら WS で progress token を受け取る（ポーリング削減）。 */
  subscribe?: boolean;
  createSocket?: ConstructorParameters<typeof CrowdSubscription>[0]['createSocket'];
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

/**
 * first-event 予算の既定値。Crowd はキュー待ち + モデルロードで最初の応答まで
 * 数十秒かかるため、env 未設定時に短い既定値で即座に error にしない。
 * CD の THEIA_CROWD_FIRST_EVENT_MS (300000) と同じ値を使う。
 */
export const DEFAULT_FIRST_EVENT_TIMEOUT_MS = 300_000;

const encoder = new TextEncoder();

/**
 * ログ用のエラー詳細を安全に整える。
 * env CROWD_API_KEY 由来のキー値と URL をマスクし、最大 160 文字に制限する。
 * headers / body などのオブジェクトは文字列化しない。
 */
function safeErrorDetail(value: unknown, apiKey: string): string {
  const raw = value instanceof Error ? value.message : typeof value === 'string' ? value : '';
  let text = raw;
  if (apiKey) text = text.split(apiKey).join('<redacted>');
  text = text.replace(/https?:\/\/[^\s"'<>)\]]+/gi, '<redacted>');
  return text.slice(0, 160);
}

/** エラー応答から code 文字列だけを安全に取り出す（最大 100 文字、失敗時は空文字）。 */
async function safeErrorCode(response: Response): Promise<string> {
  try {
    const text = await response.text();
    if (text.length > 4096) return '';
    const json = JSON.parse(text) as Record<string, unknown>;
    const err = json?.error;
    const code =
      (err && typeof err === 'object' ? (err as Record<string, unknown>).code : undefined) ??
      json?.code;
    return typeof code === 'string' ? code.slice(0, 100) : '';
  } catch {
    return '';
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

/** signal または deadline のどちらか先に来たもので reject する。 */
function abortOrDeadline(
  signal: AbortSignal,
  deadline: number,
): {
  promise: Promise<never>;
  clear: () => void;
} {
  let timer: ReturnType<typeof setTimeout>;
  let onAbort: () => void;
  const promise = new Promise<never>((_resolve, reject) => {
    onAbort = () => reject(new CrowdUnavailableError());
    timer = setTimeout(onAbort, Math.max(1, deadline - performance.now()));
    if (signal.aborted) onAbort();
    else signal.addEventListener('abort', onAbort, { once: true });
  });
  return {
    promise,
    clear() {
      clearTimeout(timer);
      signal.removeEventListener('abort', onAbort);
    },
  };
}

interface SubmitResponse {
  taskId?: string;
  id?: string;
  subscribeToken?: string;
}

/**
 * Flaxia Crowd への submit → poll アダプタ。
 *
 * 単一 deadline を全フェーズで守り、一時エラーだけを再試行する。
 * 上流レスポンスはバイト上限付きで読み、既知フィールドだけを UI へ渡す。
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
  private readonly firstEventTimeoutMs: number;
  private readonly replicas: number;
  private readonly subscribe: boolean;
  private readonly subscription: CrowdSubscription;
  private readonly doFetch: FetchLike;

  constructor(options: CrowdInferenceOptions) {
    this.baseUrl = validateBaseUrl(options.baseUrl, options.allowedHosts);
    this.apiKey = options.apiKey;
    this.model = options.model ?? 'qwen-dlm-4b';
    this.workload = options.workload ?? 'theia-inference';
    this.pollIntervalMs = positiveOr(options.pollIntervalMs, 25);
    this.maxPollIntervalMs = Math.max(
      this.pollIntervalMs,
      positiveOr(options.maxPollIntervalMs, 600),
    );
    this.timeoutMs = positiveOr(options.timeoutMs, 120_000);
    this.firstEventTimeoutMs = Math.min(
      this.timeoutMs,
      positiveOr(options.firstEventTimeoutMs, DEFAULT_FIRST_EVENT_TIMEOUT_MS),
    );
    this.replicas = Number.isSafeInteger(options.replicas)
      ? Math.min(4, Math.max(1, options.replicas!))
      : 1;
    this.subscribe = options.subscribe ?? false;
    this.subscription = new CrowdSubscription({
      baseUrl: this.baseUrl,
      createSocket: options.createSocket,
      firstEventTimeoutMs: this.firstEventTimeoutMs,
      timeoutMs: this.timeoutMs,
    });
    this.doFetch = options.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  private headers(): Headers {
    return new Headers({
      'content-type': 'application/json',
      authorization: `Bearer ${this.apiKey}`,
    });
  }

  private async readJson(
    response: Response,
    signal: AbortSignal,
    deadline: number,
  ): Promise<unknown> {
    const guard = abortOrDeadline(signal, deadline);
    try {
      if (!response.body) {
        const text = await Promise.race([response.text(), guard.promise]);
        if (encoder.encode(text).byteLength > MAX_RESPONSE_BYTES) throw new CrowdUnavailableError();
        return JSON.parse(text);
      }
      const reader = response.body.getReader();
      const chunks: Uint8Array[] = [];
      let size = 0;
      try {
        for (;;) {
          const { done, value } = await Promise.race([reader.read(), guard.promise]);
          if (done) break;
          size += value.byteLength;
          if (size > MAX_RESPONSE_BYTES) throw new CrowdUnavailableError();
          chunks.push(value);
        }
      } catch (error) {
        await reader.cancel().catch(() => undefined);
        throw error;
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
    } finally {
      guard.clear();
    }
  }

  private async submit(
    payload: Record<string, unknown>,
    parent: AbortSignal,
    deadline: number,
  ): Promise<{ taskId: string; subscribeToken?: string }> {
    const guard = abortOrDeadline(parent, Math.min(deadline, performance.now() + 30_000));
    try {
      let response: Response;
      try {
        response = await Promise.race([
          this.doFetch(`${this.baseUrl}/crowd/tasks`, {
            method: 'POST',
            headers: this.headers(),
            body: JSON.stringify({
              workload: this.workload,
              payload,
              timeoutMs: this.timeoutMs,
              priority: 3,
            }),
            signal: parent,
            redirect: 'manual',
          }),
          guard.promise,
        ]);
      } catch (error) {
        if (!(error instanceof CrowdUnavailableError)) {
          console.error(
            'crowd_submit_fetch_failed',
            error instanceof Error ? error.name : 'unknown',
            {
              message: safeErrorDetail(error, this.apiKey),
              cause: safeErrorDetail((error as { cause?: unknown } | null)?.cause, this.apiKey),
            },
          );
        }
        throw error;
      }
      // Cloudflare Workers の fetch は redirect:'error' に対応しないため、
      // manual + ステータス確認で扱う。Location / URL / headers はログに残さない。
      if (response.status >= 300 && response.status <= 399) {
        console.error('crowd_submit_redirect', response.status);
        throw new CrowdUnavailableError();
      }
      if (!response.ok) {
        console.error('crowd_submit_http', response.status, await safeErrorCode(response));
        throw new CrowdUnavailableError();
      }
      const submitted = (await this.readJson(response, parent, deadline)) as SubmitResponse;
      const taskId = [submitted.taskId, submitted.id].find(isSafeTaskId);
      if (!taskId) throw new CrowdUnavailableError();
      console.error('crowd_submit_ok', taskId);
      const subscribeToken =
        typeof submitted.subscribeToken === 'string' &&
        /^[A-Za-z0-9_.-]{1,4096}$/.test(submitted.subscribeToken)
          ? submitted.subscribeToken
          : undefined;
      return { taskId, subscribeToken };
    } catch {
      throw new CrowdUnavailableError();
    } finally {
      guard.clear();
    }
  }

  /** 最低 1 つの成功で前進し、残りの submit を abort する。 */
  private async submitAll(
    payload: Record<string, unknown>,
    parent: AbortSignal,
    deadline: number,
  ): Promise<{ taskIds: string[]; subscribeToken?: string }> {
    const internal = new AbortController();
    const combined = combineSignals(parent, internal.signal);
    const settled: Array<{ taskId: string; subscribeToken?: string }> = [];
    try {
      const tasks = Array.from({ length: this.replicas }, async () => {
        const submitted = await this.submit(payload, combined.signal, deadline);
        settled.push(submitted);
        return submitted;
      });
      const winner = await Promise.any(tasks);
      internal.abort();
      return {
        taskIds: [...new Set([winner.taskId, ...settled.map((entry) => entry.taskId)])],
        subscribeToken:
          winner.subscribeToken ?? settled.find((entry) => entry.subscribeToken)?.subscribeToken,
      };
    } catch {
      internal.abort();
      throw new CrowdUnavailableError();
    } finally {
      combined.clear();
    }
  }

  private async watch(
    taskId: string,
    parent: AbortSignal,
    deadline: number,
  ): Promise<TaskRecordLike> {
    let attempt = 0;
    while (!parent.aborted) {
      const remaining = deadline - performance.now();
      if (remaining <= 0) throw new CrowdUnavailableError();
      const base = nextPollDelay(attempt, this.pollIntervalMs, this.maxPollIntervalMs);
      await sleep(Math.max(1, Math.min(base * (0.5 + Math.random()), remaining)), parent);
      if (parent.aborted) throw new CrowdUnavailableError();

      const timed = withTimeout(
        parent,
        Math.min(Math.max(1, deadline - performance.now()), 30_000),
      );
      let terminal = false;
      try {
        const response = await this.doFetch(
          `${this.baseUrl}/crowd/tasks/${encodeURIComponent(taskId)}`,
          { headers: this.headers(), signal: timed.signal, redirect: 'manual' },
        );
        if (response.status >= 300 && response.status <= 399) {
          console.error('crowd_poll_redirect', response.status);
          terminal = true;
          throw new CrowdUnavailableError();
        }
        if (!response.ok) {
          if (response.status >= 500 || response.status === 429) {
            attempt += 1;
            continue;
          }
          console.error('crowd_poll_http', response.status);
          terminal = true;
          throw new CrowdUnavailableError();
        }
        const task = parseTaskRecord(await this.readJson(response, parent, deadline));
        if (task.status === 'failed') {
          terminal = true;
          throw new CrowdUnavailableError();
        }
        if (task.status === 'done') {
          if (extractText(task.result).length === 0) {
            terminal = true;
            throw new CrowdUnavailableError();
          }
          return task;
        }
        attempt += 1;
      } catch (error) {
        if (terminal || parent.aborted || performance.now() >= deadline) throw error;
        attempt += 1;
      } finally {
        timed.clear();
      }
    }
    throw new CrowdUnavailableError();
  }

  private async race(
    taskIds: string[],
    parent: AbortSignal,
    deadline: number,
  ): Promise<TaskRecordLike> {
    const race = new AbortController();
    const combined = combineSignals(parent, race.signal);
    const timer = setTimeout(() => race.abort(), Math.max(1, deadline - performance.now()));
    try {
      const winner = await Promise.any(
        taskIds.map((id) => this.watch(id, combined.signal, deadline)),
      );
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
    const startedAt = performance.now();
    const deadline = startedAt + this.timeoutMs;
    const firstEventDeadline = startedAt + this.firstEventTimeoutMs;
    const model = request.model ?? this.model;
    const payload = {
      messages: request.messages,
      model,
      phase: 'generate',
      // 通常チャット向けの既定の生成予算。32 トークンのブロックを 2 ブロック
      // （64 トークン）まで左から処理し、1 forward につき 1 トークンを確定する。
      // steps はブロック内の forward 上限（ブロック全体）、maxSteps は 2 ブロック
      // 分の全体の forward 予算。request.maxSteps の明示指定は維持する。
      steps: 32,
      maxNewTokens: 64,
      maxSteps: clampMaxSteps(request.maxSteps) ?? 128,
    };

    let submitted: { taskIds: string[]; subscribeToken?: string };
    try {
      submitted = await this.submitAll(payload, signal, deadline);
    } catch (error) {
      if (signal.aborted) return;
      throw error;
    }
    if (signal.aborted) return;

    let text = '';
    let result: unknown;
    const useSubscribe = this.subscribe && !!submitted.subscribeToken;
    if (useSubscribe) {
      try {
        const ws = await this.subscription.collect(
          submitted.taskIds[0],
          submitted.subscribeToken!,
          signal,
          deadline,
        );
        text = ws.text;
        result = ws.meta;
      } catch {
        if (signal.aborted) return;
        // WS が使えなければポーリングへ退避する。
      }
    }
    if (!useSubscribe || text === '') {
      let task: TaskRecordLike;
      try {
        task = await this.race(submitted.taskIds, signal, Math.min(deadline, firstEventDeadline));
      } catch (error) {
        if (signal.aborted) return;
        throw error;
      }
      if (signal.aborted || performance.now() >= deadline) return;
      result = task.result;
      text = extractText(result);
    }
    if (signal.aborted) return;
    yield { type: 'meta', meta: extractMeta(result, model) };

    let chunks = 0;
    for (const chunk of chunkText(text)) {
      if (signal.aborted) return;
      yield { type: 'token', token: chunk };
      chunks += 1;
    }
    if (signal.aborted) return;
    // usage はノードが実際に使った値を優先する。steps は result.steps（forward 回数）、
    // tokens はノードが生成トークン数を返した場合だけその値。無ければ SSE チャンク数を
    // 入れるが、これはチャンク数でありノードの step 数ではない。
    const node =
      result && typeof result === 'object' && !Array.isArray(result)
        ? (result as Record<string, unknown>)
        : undefined;
    const nodeSteps =
      typeof node?.steps === 'number' && Number.isFinite(node.steps)
        ? Math.max(0, Math.floor(node.steps))
        : undefined;
    const reportedTokens = [
      node?.tokenCount,
      node?.tokensGenerated,
      node?.generatedTokens,
      node?.newTokens,
    ].find((value): value is number => typeof value === 'number' && Number.isFinite(value));
    const generatedTokens =
      reportedTokens !== undefined
        ? Math.max(0, Math.floor(reportedTokens))
        : Array.isArray(node?.tokens) && node.tokens.every((token) => typeof token === 'string')
          ? node.tokens.length
          : chunks;
    yield {
      type: 'done',
      usage: {
        steps: nodeSteps ?? clampMaxSteps(request.maxSteps) ?? 128,
        tokens: generatedTokens,
      },
    };
  }
}

function positiveOr(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
}
