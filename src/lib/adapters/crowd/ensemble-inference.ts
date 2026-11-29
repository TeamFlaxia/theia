import { MAX_WIRE_CANVAS_CHARS, projectSpan, snapshot } from '../../core/canvas.ts';
import { DEFAULT_STOP } from '../../core/convergence.ts';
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

/** 1 ブロックのトークン数。expert は position ごとに 32 確率を返す（SPEC T1）。 */
export const BLOCK_TOKENS = 32;
/** fan-out の最大ラウンド数（THEIA_ENSEMBLE_MAX_ROUNDS の上限）。 */
export const MAX_ROUNDS = 64;
/** fan-out の既定ラウンド数（THEIA_ENSEMBLE_MAX_ROUNDS の上限）。 */
export const DEFAULT_MAX_ROUNDS = MAX_ROUNDS;
/** 収束判定より前に必ず回すラウンド数（aggregate 側の既定と同一）。 */
export const MIN_ROUNDS = DEFAULT_STOP.minStopRounds;
/** 1 forward で 1 位置だけを denoise する。 */
export const DEFAULT_STEPS = 1;
/** fan-out する expert 数（THEIA_ENSEMBLE_EXPERTS 未指定時の既定）。 */
export const DEFAULT_EXPERTS: readonly string[] = Array.from(
  { length: 8 },
  (_unused, index) => `e${index}`,
);
/** 1 ラウンドで各 expert へ渡す top-K。 */
export const TOP_K = 8;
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

/**
 * リクエストから 1 つの 32 トークン open span を持つ canvas を作る。
 * version / round は createEnsemble と host の snapshot がスタンプする。
 */
export function draftFromRequest(request: ChatRequest): DraftCanvas {
  let prompt = '';
  for (let index = request.messages.length - 1; index >= 0; index -= 1) {
    if (request.messages[index].role === 'user') {
      prompt = request.messages[index].content.trim();
      break;
    }
  }
  prompt = prompt.replace(/\s+/g, ' ').slice(0, 500) || 'Theia';
  const prefix = `${prompt} :: `;
  const block = '_'.repeat(BLOCK_TOKENS);
  const text = `${prefix}${block}`;
  return {
    text,
    spans: [{ id: 's1', start: prefix.length, end: prefix.length + BLOCK_TOKENS }],
  };
}
const MAX_RESPONSE_BYTES = 512_000;
const MAX_FETCH_MS = 30_000;

/**
 * ログ用のエラー詳細を安全に整える。
 * apiKey の値と URL をマスクし、最大 160 文字に制限する。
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
    this.experts =
      options.experts && options.experts.length > 0 ? [...options.experts] : [...DEFAULT_EXPERTS];
    this.sendExpert = options.sendExpert ?? false;
    if (options.draft && options.draft.text.length > MAX_WIRE_CANVAS_CHARS)
      throw new Error('draft_canvas_too_large');
    this.draft = options.draft;
    // 上限はハードキャップ。下限は config.minStopRounds（>= MIN_ROUNDS）が
    // shouldStop を抑制することで守る（テスト用小さな maxRounds も尊重する）。
    this.maxRounds = Math.min(positiveOr(options.maxRounds, DEFAULT_MAX_ROUNDS), MAX_ROUNDS);
    this.steps = positiveOr(options.steps, DEFAULT_STEPS);
    this.pollIntervalMs = positiveOr(options.pollIntervalMs, 25);
    this.timeoutMs = positiveOr(options.timeoutMs, 120_000);
    this.firstEventTimeoutMs = Math.min(
      this.timeoutMs,
      positiveOr(options.firstEventTimeoutMs, DEFAULT_FIRST_EVENT_TIMEOUT_MS),
    );
    // 早期収束（特に全 expert が no-op で一致する場合）を 1 ラウンドで止めない。
    // Internal-test alpha: 1 リクエスト内の span はコミット後も open/revisable に
    // 保ち、round 2..N でも expert が提案できるようにする。あくまで host 側の
    // ローカルフラグで、外部向け wire contract は replace のみのまま変えない。
    this.config = {
      ...options.config,
      minStopRounds: Math.max(options.config?.minStopRounds ?? MIN_ROUNDS, MIN_ROUNDS),
      allowRevisions: true,
      keepSpansOpen: true,
    };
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
      let response: Response;
      try {
        response = await this.doFetch(`${this.baseUrl}/crowd/tasks`, {
          method: 'POST',
          headers: this.headers(),
          body: JSON.stringify({
            workload: this.workload,
            payload,
            timeoutMs: this.timeoutMs,
            priority: 3,
          }),
          signal: timed.signal,
          redirect: 'manual',
        });
      } catch (error) {
        console.error(
          'crowd_ensemble_submit_fetch_failed',
          error instanceof Error ? error.name : 'unknown',
          {
            message: safeErrorDetail(error, this.apiKey),
            cause: safeErrorDetail((error as { cause?: unknown } | null)?.cause, this.apiKey),
          },
        );
        throw error;
      }
      // Cloudflare Workers の fetch は redirect:'error' に対応しないため、
      // manual + ステータス確認で扱う。Location / URL / headers はログに残さない。
      if (response.status >= 300 && response.status <= 399) {
        console.error('crowd_ensemble_submit_redirect', response.status);
        throw new Error('crowd_unavailable');
      }
      if (!response.ok) {
        console.error('crowd_ensemble_submit_http', response.status, await safeErrorCode(response));
        throw new Error('crowd_unavailable');
      }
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
      let redirectStatus = 0;
      try {
        const response = await this.doFetch(
          `${this.baseUrl}/crowd/tasks/${encodeURIComponent(taskId)}`,
          { headers: this.headers(), signal: timed.signal, redirect: 'manual' },
        );
        if (response.status >= 300 && response.status <= 399) {
          redirectStatus = response.status;
        } else if (!response.ok) {
          continue;
        } else {
          const guard = requestGuard(signal, deadline);
          try {
            const read = await readTextBounded(response.body, MAX_RESPONSE_BYTES, guard.promise);
            // 読み取り上限/不正なボディは network/payload 障害なので crowd_unavailable にする。
            // 「このラウンドに delta が無い」とは区別する。
            if (!read.ok) throw new Error('crowd_unavailable');
            task = JSON.parse(read.text) as TaskRecord;
          } finally {
            guard.clear();
          }
        }
      } catch {
        // fetch 例外 / 不正ボディは network 障害。空の成功に変換せず fail にする。
        // abort だけは stream 側の正常終了として扱う。
        if (signal.aborted) return [];
        throw new Error('crowd_unavailable');
      } finally {
        timed.clear();
      }
      if (redirectStatus > 0) {
        console.error('crowd_ensemble_poll_redirect', redirectStatus);
        throw new Error('crowd_unavailable');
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
      stats: {
        received: stats.received,
        applied: stats.applied,
        committed: stats.commits,
        agreement: stats.agreement,
        usedRounds: round,
        ...(stats.commitReason ? { commitReason: stats.commitReason } : {}),
        ...(stats.pollFailures > 0 ? { pollFailures: stats.pollFailures } : {}),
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
    // 実 forward 数（request.maxSteps のエコーではない）。
    let totalForwards = 0;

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
              topK: TOP_K,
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
      totalForwards += dispatched.length;

      // 各タスクの delta をそのタスクの expert に束縛し、なりすましを除く。
      // 1 台の timeout / 不正ボディでリクエスト全体を落とさないよう allSettled で
      // 成功した delta だけを畳み込み、失敗数を RoundStats に残す。
      const batches = await Promise.allSettled(
        dispatched.map(async ({ id, expert }) => {
          const deltas = await this.poll(id, signal, roundDeadline);
          // payload に expert を載せない場合も host が task の id をスタンプし、
          // 8 task が別々の expert としてマージに参加できるようにする。
          return this.sendExpert
            ? deltas.filter((delta) => isRecord(delta) && delta.expert === expert)
            : deltas.map((delta) => (isRecord(delta) ? { ...delta, expert } : delta));
        }),
      );
      if (signal.aborted) return;
      const bound: unknown[] = [];
      let pollFailures = 0;
      for (const batch of batches) {
        if (batch.status === 'fulfilled') bound.push(...batch.value);
        else pollFailures += 1;
      }
      // 全員が失敗した時だけ Crowd が利用不可だったとみなす。
      if (pollFailures === dispatched.length) throw new Error('crowd_unavailable');

      const result = reduceRound(state, bound, {
        round,
        expectedRound: round,
        expectedBaseVersion: snap.version,
        allowedExperts: dispatched.map((entry) => entry.expert),
        pollFailures,
        // SPEC T1: node は 32 位置分の tokenProbs を返さなければならない。
        expectedTokenCount: BLOCK_TOKENS,
        merge: {},
        config: this.config,
      });
      // このラウンドに delta が無くても即失敗にしない。span が open/revisable な
      // ので次のラウンドで再度提案を待ち、予算切れなら最後に graceful に確定する。
      // crowd_unavailable は上流の submit / network / deadline 失敗だけに限定する。
      state = result.state;
      // 観測だけ行う。ログ書き込みの失敗も推論結果に影響させない。
      if (this.trainingLog && result.commits.length > 0) {
        try {
          for (const entry of entriesFromRound({
            commits: result.commits,
            stats: result.stats,
            canvas: snap,
            deltas: bound,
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
        // SSE チャンク数ではなく、コミットされた実トークン数を報告する。
        totalTokens += Array.from(commit.text).length;
      }
      if (result.commits.length > 0) {
        // delta は span の replace。commit ごとに text を追記すると改訂時に古い
        // テキストが残るので、canvas の committed text 全体を snapshot として流す。
        const committed = state.canvas.spans.map((span) => span.committed).join('');
        for (const chunk of snapshotChunks(committed)) {
          if (signal.aborted) return;
          yield { type: 'token', token: chunk.token, snapshot: chunk.snapshot };
        }
      }
      // 収束は reducer の停止判定だけが決める。agreement=1 でも最低ラウンド数は回す。
      if (result.stats.stopped) break;
    }

    if (signal.aborted) return;
    // Graceful finalization: どのラウンドも確定に至らず open span が残った場合、
    // その時点の最良候補を current canvas text として出力し、error ではなく done にする。
    if (totalTokens === 0) {
      const pending = state.canvas.spans
        .filter((span) => span.open)
        .map((span) => projectSpan(span).candidate?.text ?? '')
        .filter((text) => text.length > 0)
        .join('');
      for (const chunk of snapshotChunks(pending)) {
        if (signal.aborted) return;
        yield { type: 'token', token: chunk.token, snapshot: chunk.snapshot };
      }
      totalTokens += Array.from(pending).length;
    }
    yield { type: 'done', usage: { steps: totalForwards, tokens: totalTokens } };
  }
}

/** 各チャンクに「ここまでの全文」を添付し、受け側が追記ではなく置換できるようにする。 */
function snapshotChunks(text: string): Array<{ token: string; snapshot: string }> {
  let snapshot = '';
  return chunkText(text).map((token) => {
    snapshot += token;
    return { token, snapshot };
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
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
