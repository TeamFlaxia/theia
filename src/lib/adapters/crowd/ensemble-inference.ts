import { snapshot } from '../../core/canvas.ts';
import { chunkText } from '../../core/demo.ts';
import {
  createEnsemble,
  type EnsembleConfig,
  isStopped,
  type RoundStats,
  reduceRound,
} from '../../core/ensemble.ts';
import type { ChatRequest, StreamEvent, SwarmMeta, TheiaSpan } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';
import { readTextBounded } from '../../server/body.ts';
import { isSafeTaskId, validateBaseUrl } from '../../server/security.ts';
import { entriesFromRound, type TrainingLogPort } from '../../server/training-log.ts';
import { withTimeout } from './poll.ts';

export interface DraftCanvas {
  text: string;
  spans: TheiaSpan[];
}

/** fan-out を抑える既定のラウンド数。明示指定は常に尊重する。 */
export const DEFAULT_MAX_ROUNDS = 3;
/** ラウンド内で最初の Crowd 応答を待つ既定予算（end-to-end 期限を上限とする）。 */
export const DEFAULT_FIRST_EVENT_TIMEOUT_MS = 30_000;

export interface EnsembleInferenceOptions {
  baseUrl: string;
  apiKey: string;
  model?: string;
  workload?: string;
  experts?: string[];
  /** T5 で LoRA expert が配布されるまで payload.expert は送らない。 */
  sendExpert?: boolean;
  draft?: DraftCanvas;
  maxRounds?: number;
  steps?: number;
  pollIntervalMs?: number;
  timeoutMs?: number;
  /** 各ラウンドの poll 予算。超えたら空の成功ではなく crowd_unavailable にする。 */
  firstEventTimeoutMs?: number;
  config?: Partial<EnsembleConfig>;
  allowedHosts?: readonly string[];
  fetchImpl?: (input: string, init?: RequestInit) => Promise<Response>;
  /**
   * 任意のコミットログ sink。未指定なら何も記録しない（既定）。
   * 学習は行わず、stream のイベントも変更しない。
   */
  trainingLog?: TrainingLogPort;
}

interface TaskRecord {
  status?: string;
  result?: unknown;
}

/** リクエストから canvas を作る。末尾のスロットを expert が埋める。 */
function draftFromRequest(request: ChatRequest): DraftCanvas {
  let prompt = '';
  for (let index = request.messages.length - 1; index >= 0; index -= 1) {
    if (request.messages[index].role === 'user') {
      prompt = request.messages[index].content.trim();
      break;
    }
  }
  prompt = prompt.replace(/\s+/g, ' ').slice(0, 500) || 'Theia';
  const prefix = `${prompt} ::`;
  const slots = ['____', '____', '____'];
  const text = `${prefix} ${slots.join(' ')}`;
  let cursor = prefix.length + 1;
  const spans = slots.map((slot, index) => {
    const span = { id: `s${index + 1}`, start: cursor, end: cursor + slot.length };
    cursor += slot.length + 1;
    return span;
  });
  return { text, spans };
}
const MAX_RESPONSE_BYTES = 512_000;
const MAX_FETCH_MS = 30_000;

/** deadline までの残りを fetch の timeout に変換する（最低 1ms）。 */
function fetchBudget(deadline: number): number {
  return Math.min(MAX_FETCH_MS, Math.max(1, deadline - performance.now()));
}

/** signal / deadline のどちらか先に来たものでボディ読み取りを中断する。 */
function requestGuard(
  signal: AbortSignal,
  deadline: number,
): { promise: Promise<never>; clear: () => void } {
  let timer: ReturnType<typeof setTimeout>;
  let onAbort: () => void;
  const promise = new Promise<never>((_resolve, reject) => {
    onAbort = () => reject(new Error('crowd_unavailable'));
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

/**
 * Host-owned Delta Canvas を Crowd の `phase:'denoise'` タスクへ fan-out し、
 * 返った delta を `reduceRound` で決定的に畳み込む推論アダプタ。
 *
 * クォラムは待たない。遅参・欠席はそのラウンドの不参加として扱い、
 * baseVersion / round のスタンプで古い提案を捨てる。
 */
export class EnsembleInference implements InferencePort {
  readonly mode = 'crowd' as const;
  readonly model: string;
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly workload: string;
  private readonly experts: string[];
  private readonly sendExpert: boolean;
  private readonly draft?: DraftCanvas;
  private readonly maxRounds: number;
  private readonly steps: number;
  private readonly pollIntervalMs: number;
  private readonly timeoutMs: number;
  private readonly firstEventTimeoutMs: number;
  private readonly config: Partial<EnsembleConfig>;
  private readonly doFetch: (input: string, init?: RequestInit) => Promise<Response>;
  private readonly trainingLog?: TrainingLogPort;

  constructor(options: EnsembleInferenceOptions) {
    this.baseUrl = validateBaseUrl(options.baseUrl, options.allowedHosts);
    this.apiKey = options.apiKey;
    this.model = options.model ?? 'qwen-dlm-4b';
    this.workload = options.workload ?? 'theia-inference';
    this.experts = options.experts && options.experts.length > 0 ? options.experts : ['base'];
    this.sendExpert = options.sendExpert ?? false;
    if (options.draft && options.draft.text.length > 16_000)
      throw new Error('draft_canvas_too_large');
    this.draft = options.draft;
    this.maxRounds = positiveOr(options.maxRounds, DEFAULT_MAX_ROUNDS);
    this.steps = positiveOr(options.steps, 8);
    this.pollIntervalMs = positiveOr(options.pollIntervalMs, 25);
    this.timeoutMs = positiveOr(options.timeoutMs, 120_000);
    this.firstEventTimeoutMs = Math.min(
      this.timeoutMs,
      positiveOr(options.firstEventTimeoutMs, DEFAULT_FIRST_EVENT_TIMEOUT_MS),
    );
    this.config = options.config ?? {};
    this.doFetch = options.fetchImpl ?? ((input, init) => fetch(input, init));
    this.trainingLog = options.trainingLog;
  }

  private headers(): Headers {
    return new Headers({
      'content-type': 'application/json',
      authorization: `Bearer ${this.apiKey}`,
    });
  }

  /** response.json() / response.text() の代わりにバイト上限付きで読む。 */
  private async readJson(
    response: Response,
    signal: AbortSignal,
    deadline: number,
  ): Promise<unknown> {
    const guard = requestGuard(signal, deadline);
    try {
      const read = await readTextBounded(response.body, MAX_RESPONSE_BYTES, guard.promise);
      if (!read.ok) {
        throw new Error(
          read.error === 'payload_too_large' ? 'response_too_large' : 'invalid_response',
        );
      }
      return JSON.parse(read.text) as unknown;
    } finally {
      guard.clear();
    }
  }

  private async submit(
    payload: Record<string, unknown>,
    signal: AbortSignal,
    deadline: number,
  ): Promise<string> {
    const timed = withTimeout(signal, fetchBudget(deadline));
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
      if (!response.ok) throw new Error('crowd_submit_failed');
      const body = (await this.readJson(response, signal, deadline)) as {
        taskId?: string;
        id?: string;
      };
      const taskId = body.taskId ?? body.id;
      if (!isSafeTaskId(taskId)) throw new Error('invalid_task_id');
      return taskId;
    } finally {
      timed.clear();
    }
  }

  private async poll(taskId: string, signal: AbortSignal, deadline: number): Promise<unknown[]> {
    for (;;) {
      if (signal.aborted) return [];
      // 期限切れは「このラウンドは何もなかった」ではなく失敗として扱う。
      if (performance.now() >= deadline) throw new Error('crowd_unavailable');
      const wait = Math.min(this.pollIntervalMs, Math.max(1, deadline - performance.now()));
      await sleep(wait, signal);
      if (signal.aborted) return [];
      if (performance.now() >= deadline) throw new Error('crowd_unavailable');

      const timed = withTimeout(signal, fetchBudget(deadline));
      let task: TaskRecord | undefined;
      try {
        const response = await this.doFetch(
          `${this.baseUrl}/crowd/tasks/${encodeURIComponent(taskId)}`,
          { headers: this.headers(), signal: timed.signal, redirect: 'error' },
        );
        if (!response.ok) continue;
        const guard = requestGuard(signal, deadline);
        try {
          const read = await readTextBounded(response.body, MAX_RESPONSE_BYTES, guard.promise);
          if (!read.ok) return [];
          task = JSON.parse(read.text) as TaskRecord;
        } finally {
          guard.clear();
        }
      } catch {
        return [];
      } finally {
        timed.clear();
      }
      // fetch が abort を無視して遅れて返っても、予算超過は fail にする。
      if (performance.now() >= deadline) throw new Error('crowd_unavailable');
      if (!task || typeof task !== 'object') continue;
      if (task.status === 'failed') return [];
      if (task.status !== 'done') continue;
      const result = task.result;
      if (result && typeof result === 'object') {
        const deltas = (result as Record<string, unknown>).deltas;
        return Array.isArray(deltas) ? deltas : [];
      }
      return [];
    }
  }

  private meta(
    round: number,
    stats: RoundStats,
    activeExperts: readonly string[],
    model: string,
  ): SwarmMeta {
    return {
      engine: 'crowd',
      model,
      paths: Math.max(1, activeExperts.length),
      nodes: (activeExperts.length > 0 ? activeExperts : ['base']).map((expert) => ({
        id: expert,
        label: expert,
        weight: Number((1 / Math.max(1, activeExperts.length)).toFixed(3)),
        confidence: stats.received > 0 ? 0.5 : 0,
        status: stats.received > 0 ? 'committed' : 'dropped',
        latencyMs: 0,
      })),
      merge: {
        rule: 'confidence-count',
        temperature: 0.6,
        strength: 64,
        steps: [
          {
            step: round,
            totalSteps: this.maxRounds,
            committed: stats.committedSpans,
            masked: stats.openSpans,
            confidence: stats.agreement,
            activeNodes: activeExperts.length,
          },
        ],
      },
    };
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    // 全ラウンドで共有する 1 リクエスト 1 つの deadline。ラウンドごとに作り直さない。
    const deadline = performance.now() + this.timeoutMs;
    const model = request.model ?? this.model;
    const draft = this.draft ?? draftFromRequest(request);
    let state = createEnsemble(draft.text, draft.spans, {
      round: 0,
      config: this.config,
    });
    let totalTokens = 0;

    for (let round = 1; round <= this.maxRounds; round += 1) {
      if (signal.aborted) return;
      // ラウンドをまたいで期限を過ぎたら、空の成功を出さず即失敗させる。
      if (performance.now() >= deadline) throw new Error('crowd_unavailable');
      if (isStopped(state, this.config)) break;
      const roundDeadline = Math.min(deadline, performance.now() + this.firstEventTimeoutMs);
      const roundStartedAt = performance.now();
      const snap = snapshot(state.canvas);
      const settled = await Promise.allSettled(
        this.experts.map((expert) =>
          this.submit(
            {
              messages: request.messages,
              model,
              phase: 'denoise',
              canvas: snap,
              ...(this.sendExpert ? { expert } : {}),
              round,
              steps: this.steps,
            },
            signal,
            roundDeadline,
          ),
        ),
      );
      if (signal.aborted) return;
      if (performance.now() >= deadline) throw new Error('crowd_unavailable');
      const dispatched = settled.flatMap((entry, index) =>
        entry.status === 'fulfilled' ? [{ id: entry.value, expert: this.experts[index] }] : [],
      );
      if (dispatched.length === 0) throw new Error('crowd_unavailable');

      // 各タスクの delta をそのタスクの expert に束縛し、なりすましを除く。
      const batches = await Promise.all(
        dispatched.map(async ({ id, expert }) => {
          const deltas = await this.poll(id, signal, roundDeadline);
          if (!this.sendExpert) return deltas;
          return deltas.filter(
            (delta) =>
              !!delta &&
              typeof delta === 'object' &&
              !Array.isArray(delta) &&
              (delta as Record<string, unknown>).expert === expert,
          );
        }),
      );
      if (signal.aborted) return;

      const result = reduceRound(state, batches.flat(), {
        round,
        expectedRound: round,
        expectedBaseVersion: snap.version,
        allowedExperts: this.sendExpert ? dispatched.map((entry) => entry.expert) : undefined,
        config: this.config,
      });
      if (
        batches.every((batch) => batch.length === 0) ||
        (result.stats.received === 0 && result.stats.commits === 0)
      ) {
        // 全 expert が何も返さない場合は成功として振る舞わず、demo へ退避させる。
        throw new Error('crowd_unavailable');
      }
      state = result.state;
      // 観測だけ行う。ログ書き込みの失敗も推論結果に影響させない。
      if (this.trainingLog && result.commits.length > 0) {
        try {
          for (const entry of entriesFromRound({
            commits: result.commits,
            stats: result.stats,
            canvas: snap,
            deltas: batches.flat(),
            latencyMs: performance.now() - roundStartedAt,
            timestamp: Date.now(),
            conversationId: request.conversationId,
          })) {
            this.trainingLog.append(entry);
          }
        } catch {
          // Training log は best-effort。stream は変更せず続ける。
        }
      }
      yield {
        type: 'meta',
        meta: this.meta(
          round,
          result.stats,
          dispatched.map((entry) => entry.expert),
          model,
        ),
      };

      for (const commit of result.commits) {
        for (const chunk of chunkText(commit.text)) {
          if (signal.aborted) return;
          yield { type: 'token', token: chunk };
          totalTokens += 1;
        }
      }
      if (result.stats.stopped) break;
    }

    if (signal.aborted) return;
    yield { type: 'done', usage: { steps: state.round, tokens: totalTokens } };
  }
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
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

function positiveOr(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
}
