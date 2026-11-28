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
import { isSafeTaskId, validateBaseUrl } from '../../server/security.ts';
import { entriesFromRound, type TrainingLogPort } from '../../server/training-log.ts';
import { withTimeout } from './poll.ts';

export interface DraftCanvas {
  text: string;
  spans: TheiaSpan[];
}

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
    this.maxRounds = positiveOr(options.maxRounds, 8);
    this.steps = positiveOr(options.steps, 8);
    this.pollIntervalMs = positiveOr(options.pollIntervalMs, 25);
    this.timeoutMs = positiveOr(options.timeoutMs, 120_000);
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

  private async submit(payload: Record<string, unknown>, signal: AbortSignal): Promise<string> {
    const timed = withTimeout(signal, Math.min(this.timeoutMs, 30_000));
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
      const body = (await response.json()) as { taskId?: string; id?: string };
      const taskId = body.taskId ?? body.id;
      if (!isSafeTaskId(taskId)) throw new Error('invalid_task_id');
      return taskId;
    } finally {
      timed.clear();
    }
  }

  private async poll(taskId: string, signal: AbortSignal): Promise<unknown[]> {
    const deadline = performance.now() + this.timeoutMs;
    for (;;) {
      if (signal.aborted || performance.now() >= deadline) return [];
      const wait = Math.min(this.pollIntervalMs, Math.max(1, deadline - performance.now()));
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          signal.removeEventListener('abort', onAbort);
          resolve();
        }, wait);
        const onAbort = () => {
          clearTimeout(timer);
          signal.removeEventListener('abort', onAbort);
          resolve();
        };
        signal.addEventListener('abort', onAbort, { once: true });
      });
      if (signal.aborted) return [];
      const timed = withTimeout(signal, Math.min(this.timeoutMs, 30_000));
      try {
        const response = await this.doFetch(
          `${this.baseUrl}/crowd/tasks/${encodeURIComponent(taskId)}`,
          { headers: this.headers(), signal: timed.signal, redirect: 'error' },
        );
        if (!response.ok) continue;
        const text = await response.text();
        if (new TextEncoder().encode(text).byteLength > MAX_RESPONSE_BYTES) return [];
        const task = JSON.parse(text) as TaskRecord;
        if (task.status === 'failed') return [];
        if (task.status !== 'done') continue;
        const result = task.result;
        if (result && typeof result === 'object') {
          const deltas = (result as Record<string, unknown>).deltas;
          return Array.isArray(deltas) ? deltas : [];
        }
        return [];
      } catch {
        return [];
      } finally {
        timed.clear();
      }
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
    const model = request.model ?? this.model;
    const draft = this.draft ?? draftFromRequest(request);
    let state = createEnsemble(draft.text, draft.spans, {
      round: 0,
      config: this.config,
    });
    let totalTokens = 0;

    for (let round = 1; round <= this.maxRounds; round += 1) {
      if (signal.aborted || isStopped(state, this.config)) break;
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
          ),
        ),
      );
      if (signal.aborted) return;
      const dispatched = settled.flatMap((entry, index) =>
        entry.status === 'fulfilled' ? [{ id: entry.value, expert: this.experts[index] }] : [],
      );
      if (dispatched.length === 0) throw new Error('crowd_unavailable');

      // 各タスクの delta をそのタスクの expert に束縛し、なりすましを除く。
      const batches = await Promise.all(
        dispatched.map(async ({ id, expert }) => {
          const deltas = await this.poll(id, signal);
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

function positiveOr(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
}
