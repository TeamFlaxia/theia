import type { ChatMessage, ChatRequest, StreamEvent } from '../core/types.ts';
import type { TheiaDeps } from './compose.ts';

const MAX_BODY_BYTES = 256 * 1024;
const MAX_MESSAGES = 64;
const MAX_CHARS = 64_000;

function corsHeaders(): Record<string, string> {
  return {
    // Public demo. Tighten to THEIA_ALLOWED_ORIGIN when the service is embedded
    // on a known host.
    'access-control-allow-origin': '*',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'content-type, accept',
    'access-control-max-age': '86400',
  };
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json; charset=utf-8', ...corsHeaders() },
  });
}

function isMessage(value: unknown): value is ChatMessage {
  if (!value || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;
  if (record.role !== 'user' && record.role !== 'assistant' && record.role !== 'system') {
    return false;
  }
  return typeof record.content === 'string';
}

function parseChatRequest(value: unknown): ChatRequest | null {
  if (!value || typeof value !== 'object') return null;
  const record = value as Record<string, unknown>;
  if (!Array.isArray(record.messages) || record.messages.length === 0) return null;
  if (record.messages.length > MAX_MESSAGES) return null;
  if (!record.messages.every(isMessage)) return null;

  let chars = 0;
  for (const message of record.messages as ChatMessage[]) {
    chars += message.content.length;
  }
  if (chars > MAX_CHARS) return null;

  return {
    messages: record.messages as ChatMessage[],
    model: typeof record.model === 'string' ? record.model : undefined,
    conversationId: typeof record.conversationId === 'string' ? record.conversationId : undefined,
    maxSteps: typeof record.maxSteps === 'number' ? record.maxSteps : undefined,
  };
}

async function readJson(
  request: Request,
): Promise<{ ok: true; value: unknown } | { ok: false; status: number; error: string }> {
  const length = Number(request.headers.get('content-length') ?? '0');
  if (Number.isFinite(length) && length > MAX_BODY_BYTES) {
    return { ok: false, status: 413, error: 'payload_too_large' };
  }
  try {
    return { ok: true, value: await request.json() };
  } catch {
    return { ok: false, status: 400, error: 'invalid_json' };
  }
}

function sse(event: StreamEvent): string {
  return `data: ${JSON.stringify(event)}\n\n`;
}

async function handleChat(request: Request, deps: TheiaDeps): Promise<Response> {
  const parsed = await readJson(request);
  if (!parsed.ok) return json({ error: parsed.error }, parsed.status);

  const chatRequest = parseChatRequest(parsed.value);
  if (!chatRequest) return json({ error: 'invalid_chat_request' }, 400);

  const abort = new AbortController();
  const onAbort = () => abort.abort();
  request.signal.addEventListener('abort', onAbort, { once: true });

  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: StreamEvent) => {
        try {
          controller.enqueue(encoder.encode(sse(event)));
        } catch {
          // The client went away between events.
        }
      };

      try {
        for await (const event of deps.inference.stream(chatRequest, abort.signal)) {
          send(event);
          if (event.type === 'done' || event.type === 'error') break;
        }
      } catch (error) {
        send({
          type: 'error',
          message: error instanceof Error ? error.message : 'inference failed',
        });
      } finally {
        request.signal.removeEventListener('abort', onAbort);
        try {
          controller.close();
        } catch {
          // already closed
        }
      }
    },
    cancel() {
      abort.abort();
    },
  });

  return new Response(stream, {
    headers: {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      connection: 'keep-alive',
      'x-accel-buffering': 'no',
      ...corsHeaders(),
    },
  });
}

/**
 * プラットフォーム非依存の HTTP ハンドラ。
 *
 * 入力は Web 標準の Request、出力は Web 標準の Response だけ。Cloudflare
 * Pages Functions / Node / Vite dev middleware / 将来の任意のホストから
 * 同じ関数を呼べる。
 */
export async function handleApi(request: Request, deps: TheiaDeps): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, '') || '/';

  if (request.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeaders() });
  }

  if (path === '/api/health' && request.method === 'GET') {
    return json({
      ok: true,
      service: 'theia',
      version: deps.version,
      mode: deps.requestedMode,
      inference: deps.inference.mode,
      model: deps.inference.model,
    });
  }

  if (path === '/api/chat' && request.method === 'POST') {
    return handleChat(request, deps);
  }

  return json({ error: 'not_found', path }, 404);
}
