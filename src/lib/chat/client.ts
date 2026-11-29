import type { ChatMessage, StreamEvent } from '../core/types.ts';

export interface StreamHandlers {
  onMeta: (meta: Extract<StreamEvent, { type: 'meta' }>['meta']) => void;
  onToken: (token: string, snapshot?: string) => void;
  onDone: (usage?: { steps: number; tokens: number }) => void;
  onError: (message: string) => void;
}

function dispatch(event: StreamEvent, handlers: StreamHandlers): void {
  switch (event.type) {
    case 'meta':
      handlers.onMeta(event.meta);
      break;
    case 'token':
      handlers.onToken(event.token, event.snapshot);
      break;
    case 'done':
      handlers.onDone(event.usage);
      break;
    case 'error':
      handlers.onError(event.message);
      break;
  }
}

/** /api/chat の SSE を読み、イベントごとにコールバックする。 */
export async function streamChat(
  messages: Pick<ChatMessage, 'role' | 'content'>[],
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'content-type': 'application/json', accept: 'text/event-stream' },
    body: JSON.stringify({ messages }),
    signal,
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new Error(
      `Theia API error (${response.status})${detail ? `: ${detail.slice(0, 200)}` : ''}`,
    );
  }
  if (!response.body) throw new Error('Theia API returned no stream.');

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;

    let boundary = buffer.indexOf('\n\n');
    while (boundary !== -1) {
      const chunk = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);

      for (const line of chunk.split('\n')) {
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (!payload) continue;
        try {
          dispatch(JSON.parse(payload) as StreamEvent, handlers);
        } catch {
          // Ignore malformed keep-alive lines.
        }
      }
      boundary = buffer.indexOf('\n\n');
    }
  }
}

/** ヘルスチェック（UI のフッター表示用）。 */
export async function fetchHealth(signal?: AbortSignal): Promise<{
  ok: boolean;
  mode: string;
  inference: string;
  model: string;
  version: string;
  degraded?: boolean;
  reason?: string;
} | null> {
  try {
    const response = await fetch('/api/health', { signal });
    if (!response.ok) return null;
    return (await response.json()) as {
      ok: boolean;
      mode: string;
      inference: string;
      model: string;
      version: string;
      degraded?: boolean;
      reason?: string;
    };
  } catch {
    return null;
  }
}
