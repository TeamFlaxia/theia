/** Minimal WebSocket の形。Node / Workers / テストの実装を差し替えられるようにする。 */
export interface SocketLike {
  readonly url: string;
  protocol?: string;
  onopen?: (() => void) | null;
  onmessage: ((event: { data: string }) => void) | null;
  onclose: (() => void) | null;
  onerror: ((error: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

export type SocketFactory = (url: string, protocols?: string | string[]) => SocketLike;

export interface CrowdSubscriptionOptions {
  baseUrl: string;
  createSocket?: SocketFactory;
  firstEventTimeoutMs?: number;
  /** 最初のフレーム以降も含めた subscribe 全体の予算。 */
  timeoutMs?: number;
}

export interface SubscriptionResult {
  text: string;
  meta?: unknown;
}

const PROTOCOL = 'flaxia-subscribe-v1';
const SUBSCRIBE_TOKEN = /^[A-Za-z0-9_.-]{1,4096}$/;
const TASK_ID = /^[A-Za-z0-9_-]{1,128}$/;
const MAX_EVENT_CHARS = 128_000;

/**
 * Crowd の `/crowd/subscribe` から progress token を受け取る。
 *
 * Worker 契約: URL は `?taskId=`（トークンはクエリに載せない）、
 * subprotocol は `flaxia-subscribe-v1` と `bearer.<subscribeToken>`、
 * open 直後に flow-control v1 を送り、各 token に ack を返す。
 */
export class CrowdSubscription {
  private readonly baseUrl: string;
  private readonly createSocket: SocketFactory;
  private readonly firstEventTimeoutMs: number;
  private readonly timeoutMs: number;

  constructor(options: CrowdSubscriptionOptions) {
    this.baseUrl = options.baseUrl
      .replace(/\/+$/, '')
      .replace(/\/crowd$/, '')
      .replace(/^https:/, 'wss:');
    this.createSocket =
      options.createSocket ??
      ((url, protocols) => new WebSocket(url, protocols) as unknown as SocketLike);
    this.firstEventTimeoutMs =
      typeof options.firstEventTimeoutMs === 'number' &&
      Number.isFinite(options.firstEventTimeoutMs) &&
      options.firstEventTimeoutMs > 0
        ? options.firstEventTimeoutMs
        : 8_000;
    this.timeoutMs =
      typeof options.timeoutMs === 'number' &&
      Number.isFinite(options.timeoutMs) &&
      options.timeoutMs > 0
        ? options.timeoutMs
        : 120_000;
  }

  /**
   * @param deadline リクエスト全体の期限（performance.now() 基準）。渡された場合は
   *   設定された timeoutMs より短い残り時間が全体予算として使われる。
   */
  collect(
    taskId: string,
    token: string,
    signal: AbortSignal,
    deadline?: number,
  ): Promise<SubscriptionResult> {
    return new Promise<SubscriptionResult>((resolve, reject) => {
      if (signal.aborted) return reject(new Error('aborted'));
      if (!TASK_ID.test(taskId)) return reject(new Error('invalid_task_id'));
      if (!SUBSCRIBE_TOKEN.test(token)) return reject(new Error('invalid_subscribe_token'));

      const url = `${this.baseUrl}/crowd/subscribe?taskId=${encodeURIComponent(taskId)}`;
      let socket: SocketLike;
      try {
        socket = this.createSocket(url, [PROTOCOL, `bearer.${token}`]);
      } catch (error) {
        return reject(error);
      }

      let text = '';
      let meta: unknown;
      let settled = false;
      let firstTimer: ReturnType<typeof setTimeout>;
      let totalTimer: ReturnType<typeof setTimeout>;
      const seenSequences = new Set<number>();

      const cleanup = () => {
        clearTimeout(firstTimer);
        clearTimeout(totalTimer);
        socket.onopen = null;
        socket.onmessage = null;
        socket.onclose = null;
        socket.onerror = null;
        signal.removeEventListener('abort', onAbort);
      };
      const finish = (fn: () => void) => {
        if (settled) return;
        settled = true;
        cleanup();
        try {
          socket.close();
        } catch {
          // already closed
        }
        fn();
      };
      const onAbort = () => finish(() => reject(new Error('aborted')));
      signal.addEventListener('abort', onAbort, { once: true });
      firstTimer = setTimeout(
        () => finish(() => reject(new Error('first_event_timeout'))),
        this.firstEventTimeoutMs,
      );
      // 既知フレームが続いても `done` が来ない場合は無限待ちしない。
      const totalMs =
        typeof deadline === 'number' && Number.isFinite(deadline)
          ? Math.max(1, Math.min(this.timeoutMs, deadline - performance.now()))
          : this.timeoutMs;
      totalTimer = setTimeout(() => finish(() => reject(new Error('subscribe_timeout'))), totalMs);

      socket.onopen = () => {
        try {
          socket.send(JSON.stringify({ type: 'flow-control', version: 1 }));
        } catch {
          finish(() => reject(new Error('subscribe_send_failed')));
        }
      };
      socket.onerror = (error) =>
        finish(() => reject(error instanceof Error ? error : new Error('subscribe_error')));
      socket.onclose = () => finish(() => reject(new Error('subscribe_closed')));
      socket.onmessage = (event) => {
        if (typeof event?.data !== 'string' || event.data.length > MAX_EVENT_CHARS) return;
        let payload: unknown;
        try {
          payload = JSON.parse(event.data);
        } catch {
          return;
        }
        if (!payload || typeof payload !== 'object') return;
        const record = payload as Record<string, unknown>;
        // 未知のフレームは「最初のイベント」ではない。first-event タイマーを
        // 止めず、既知フレームが来るまで待ち続ける。
        if (
          record.type !== 'token' &&
          record.type !== 'reset' &&
          record.type !== 'error' &&
          record.type !== 'done'
        ) {
          return;
        }
        clearTimeout(firstTimer);

        if (record.type === 'token' && typeof record.token === 'string') {
          const sequence = record.sequence;
          if (typeof sequence !== 'number' || !Number.isInteger(sequence) || sequence < 0) return;
          if (seenSequences.has(sequence)) return;
          seenSequences.add(sequence);
          text = (text + record.token).slice(0, 64_000);
          try {
            socket.send(JSON.stringify({ type: 'ack', sequence }));
          } catch {
            finish(() => reject(new Error('subscribe_send_failed')));
          }
          return;
        }
        if (record.type === 'reset') {
          text = '';
          seenSequences.clear();
          return;
        }
        if (record.type === 'error') {
          const message =
            typeof record.error === 'string' ? record.error.slice(0, 200) : 'subscribe_error';
          finish(() => reject(new Error(message)));
          return;
        }
        if (record.type === 'done') {
          if ('result' in record) meta = (record as { result?: unknown }).result;
          finish(() => resolve({ text, meta }));
        }
      };
    });
  }
}
