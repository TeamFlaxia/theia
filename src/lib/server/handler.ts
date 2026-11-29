import type { ChatMessage, ChatRequest, StreamEvent } from '../core/types.ts';
import { readJsonBounded } from './body.ts';
import type { TheiaDeps } from './compose.ts';
import {
  clampMaxSteps,
  corsHeaders,
  isRequestOriginAllowed,
  isSafeTaskId,
  sanitizeError,
  validateModelId,
} from './security.ts';

const MAX_BODY_BYTES = 256 * 1024;
const MAX_MESSAGES = 64;
const MAX_CHARS = 64_000;

function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      ...headers,
    },
  });
}

function isMessage(value: unknown): value is ChatMessage {
  if (!value || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;
  if (record.role !== 'user' && record.role !== 'assistant') return false;
  if (typeof record.content !== 'string' || record.content.length > MAX_CHARS) return false;
  if (record.id !== undefined && typeof record.id !== 'string') return false;
  if (record.createdAt !== undefined && typeof record.createdAt !== 'number') return false;
  return true;
}

function parseChatRequest(value: unknown): ChatRequest | null {
  if (!value || typeof value !== 'object') return null;
  const record = value as Record<string, unknown>;
  if (!Array.isArray(record.messages) || record.messages.length === 0) return null;
  if (record.messages.length > MAX_MESSAGES) return null;
  if (!record.messages.every(isMessage)) return null;
  if (record.model !== undefined && !validateModelId(record.model)) return null;

  let chars = 0;
  for (const message of record.messages as ChatMessage[]) {
    chars += message.content.length;
  }
  if (chars > MAX_CHARS) return null;
  if (record.conversationId !== undefined && !isSafeTaskId(record.conversationId)) return null;

  return {
    messages: (record.messages as ChatMessage[]).map((message) => ({
      role: message.role,
      content: message.content,
      ...(typeof message.id === 'string' ? { id: message.id.slice(0, 128) } : {}),
      ...(typeof message.createdAt === 'number' ? { createdAt: message.createdAt } : {}),
    })),
    model: typeof record.model === 'string' ? record.model : undefined,
    conversationId: typeof record.conversationId === 'string' ? record.conversationId : undefined,
    maxSteps: clampMaxSteps(record.maxSteps),
  };
}

function sse(event: StreamEvent): string {
  return `data: ${JSON.stringify(event)}\n\n`;
}

async function handleChat(request: Request, deps: TheiaDeps): Promise<Response> {
  const cors = corsHeaders(request.headers.get('origin') ?? undefined, deps.allowedOrigin);
  const contentType = (request.headers.get('content-type') ?? '').toLowerCase();
  if (!/^application\/json(?:\s*;|$)/.test(contentType)) {
    return json({ error: 'unsupported_media_type' }, 415, cors);
  }

  const parsed = await readJsonBounded(request, MAX_BODY_BYTES);
  if (!parsed.ok) return json({ error: parsed.error }, parsed.status, cors);

  const chatRequest = parseChatRequest(parsed.value);
  if (!chatRequest) return json({ error: 'invalid_chat_request' }, 400, cors);

  const abort = new AbortController();
  const onAbort = () => abort.abort();
  if (request.signal.aborted) abort.abort();
  else request.signal.addEventListener('abort', onAbort, { once: true });

  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: StreamEvent) => {
        const safe: StreamEvent =
          event.type === 'error'
            ? { type: 'error', message: sanitizeError({ code: event.message }) }
            : event;
        if (deps.requestedMode === 'crowd') {
          if (safe.type === 'error') deps.runtimeReason = safe.message;
          else if (safe.type === 'meta') deps.runtimeReason = undefined;
        }
        try {
          controller.enqueue(encoder.encode(sse(safe)));
        } catch {
          // The client went away between events.
        }
      };

      let heartbeat: ReturnType<typeof setInterval> | undefined;
      try {
        // SSE コメントで接続を即通知し、生成中のアイドル切断を防ぐ。
        controller.enqueue(encoder.encode(': connected\n\n'));
        heartbeat = setInterval(() => {
          try {
            controller.enqueue(encoder.encode(': ping\n\n'));
          } catch {
            // client gone
          }
        }, 15_000);

        for await (const event of deps.inference.stream(chatRequest, abort.signal)) {
          if (abort.signal.aborted) break;
          send(event);
          if (event.type === 'done' || event.type === 'error') break;
        }
      } catch (error) {
        if (!abort.signal.aborted) {
          send({ type: 'error', message: sanitizeError(error, deps.inference.mode) });
        }
      } finally {
        if (heartbeat) clearInterval(heartbeat);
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
      'x-accel-buffering': 'no',
      ...cors,
    },
  });
}

/**
 * プラットフォーム非依存の HTTP ハンドラ。
 *
 * 入力は Web 標準の Request、出力は Web 標準の Response だけ。
 */
export async function handleApi(request: Request, deps: TheiaDeps): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, '') || '/';
  const origin = request.headers.get('origin') ?? undefined;
  const cors = corsHeaders(origin, deps.allowedOrigin);

  if (!isRequestOriginAllowed(origin, request.method, deps.allowedOrigin)) {
    return json({ error: 'origin_forbidden' }, 403, cors);
  }

  if (request.method === 'OPTIONS') {
    if (path !== '/api/chat' && path !== '/api/health') {
      return json({ error: 'not_found', path }, 404, cors);
    }
    return new Response(null, { status: 204, headers: cors });
  }

  if (path === '/api/health' && request.method === 'GET') {
    return json(
      {
        ok: true,
        service: 'theia',
        version: deps.version,
        mode: deps.requestedMode,
        inference: deps.inference.mode,
        degraded:
          deps.requestedMode === 'crowd' &&
          (deps.inference.mode !== 'crowd' ||
            deps.degradedReason !== undefined ||
            deps.runtimeReason !== undefined),
        reason: deps.degradedReason ?? deps.runtimeReason,
        model: deps.inference.model,
      },
      200,
      cors,
    );
  }

  if (path === '/api/chat' && request.method === 'POST') {
    return handleChat(request, deps);
  }

  if (path === '/api/chat' || path === '/api/health') {
    return json({ error: 'method_not_allowed' }, 405, {
      ...cors,
      allow: path === '/api/chat' ? 'POST, OPTIONS' : 'GET, OPTIONS',
    });
  }

  return json({ error: 'not_found', path }, 404, cors);
}
