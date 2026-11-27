/** Minimal WebSocket の形。Node / Workers / テストの実装を差し替えられるようにする。 */
export interface SocketLike {
  readonly url: string;
  onmessage: ((event: { data: string }) => void) | null;
  onclose: (() => void) | null;
  onerror: ((error: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

export type SocketFactory = (url: string, protocols?: string | string[]) => SocketLike;

export interface CrowdSubscriptionOptions {
  baseUrl: string;
  apiKey: string;
  createSocket?: SocketFactory;
}

const PROTOCOL = 'flaxia-subscribe-v1';
const MAX_EVENT_BYTES = 128_000;

/**
 * Crowd の `/crowd/subscribe` を通して progress token を受け取る。
 *
 * ポーリングの代わりに使うことで中央オーケストレータへの GET を減らし、
 * 生成完了を待たずに最初のトークンを UI へ流せる。flow-control の ack を
 * 毎トークン送るため、低速クライアントでも上流が背圧をかけられる。
 */
export class CrowdSubscription {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly createSocket: SocketFactory;

  constructor(options: CrowdSubscriptionOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, '').replace(/\/crowd$/, '');
    this.apiKey = options.apiKey;
    this.createSocket =
      options.createSocket ??
      ((url, protocols) => new WebSocket(url, protocols) as unknown as SocketLike);
  }

  /** 完了までにストリームされたトークンを連結して返す。 */
  collect(token: string, signal: AbortSignal): Promise<string> {
    return new Promise<string>((resolve, reject) => {
      if (signal.aborted) {
        reject(new Error('aborted'));
        return;
      }
      if (!/^[A-Za-z0-9_-]+$/.test(token)) {
        reject(new Error('invalid_subscribe_token'));
        return;
      }

      const url = `${this.baseUrl}/crowd/subscribe?token=${encodeURIComponent(token)}`;
      let socket: SocketLike;
      try {
        socket = this.createSocket(url, [PROTOCOL, `bearer.${this.apiKey}`]);
      } catch (error) {
        reject(error);
        return;
      }

      let text = '';
      let settled = false;
      const cleanup = () => {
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

      socket.onerror = (error) => {
        finish(() => reject(error instanceof Error ? error : new Error('subscribe_error')));
      };
      socket.onclose = () => finish(() => reject(new Error('subscribe_closed')));
      socket.onmessage = (event) => {
        let payload: unknown;
        try {
          if (typeof event?.data !== 'string') return;
          if (new TextEncoder().encode(event.data).byteLength > MAX_EVENT_BYTES) return;
          payload = JSON.parse(event.data);
        } catch {
          return;
        }
        if (!payload || typeof payload !== 'object') return;
        const record = payload as Record<string, unknown>;

        if (record.type === 'token' && typeof record.token === 'string') {
          text += record.token;
          if (text.length > 64_000) {
            finish(() => reject(new Error('subscribe_payload_too_large')));
            return;
          }
          try {
            socket.send(JSON.stringify({ type: 'ack', sequence: record.sequence }));
          } catch {
            finish(() => reject(new Error('subscribe_send_failed')));
          }
          return;
        }
        if (record.type === 'error') {
          const message =
            typeof record.message === 'string' ? record.message.slice(0, 200) : 'subscribe_error';
          finish(() => reject(new Error(message)));
          return;
        }
        if (record.type === 'done') {
          finish(() => resolve(text));
        }
      };
    });
  }
}
