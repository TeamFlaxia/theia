import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { StreamEvent } from '../src/lib/core/types.ts';
import { createDeps } from '../src/lib/server/compose.ts';
import { handleApi } from '../src/lib/server/handler.ts';

const deps = createDeps({ THEIA_DEMO_DELAY_MS: '0' });

function parseSse(body: string): StreamEvent[] {
  return body
    .split('\n\n')
    .map((chunk) => chunk.trim())
    .filter(Boolean)
    .map((chunk) => {
      const line = chunk.split('\n').find((item) => item.startsWith('data:'));
      assert.ok(line, 'each SSE event must have a data line');
      return JSON.parse(line.slice(5).trim()) as StreamEvent;
    });
}

describe('GET /api/health', () => {
  it('reports the service and inference mode', async () => {
    const response = await handleApi(new Request('http://localhost/api/health'), deps);
    assert.equal(response.status, 200);
    const body = (await response.json()) as Record<string, unknown>;
    assert.equal(body.ok, true);
    assert.equal(body.service, 'theia');
    assert.equal(body.inference, 'demo');
  });
});

describe('POST /api/chat', () => {
  it('streams meta, tokens, and done', async () => {
    const response = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          messages: [{ role: 'user', content: 'Theia の仕組みを教えて' }],
        }),
      }),
      deps,
    );

    assert.equal(response.status, 200);
    assert.match(response.headers.get('content-type') ?? '', /text\/event-stream/);

    const events = parseSse(await response.text());
    assert.equal(events[0].type, 'meta');
    assert.ok(events.some((event) => event.type === 'token'));
    assert.equal(events.at(-1)?.type, 'done');

    const text = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.ok(text.length > 0);
  });

  it('rejects an invalid body', async () => {
    const response = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ messages: [] }),
      }),
      deps,
    );
    assert.equal(response.status, 400);
  });

  it('rejects non-JSON bodies', async () => {
    const response = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: 'not json',
      }),
      deps,
    );
    assert.equal(response.status, 400);
  });
});

describe('routing', () => {
  it('returns 404 for unknown API paths', async () => {
    const response = await handleApi(new Request('http://localhost/api/nope'), deps);
    assert.equal(response.status, 404);
  });

  it('answers CORS preflight', async () => {
    const response = await handleApi(
      new Request('http://localhost/api/chat', { method: 'OPTIONS' }),
      deps,
    );
    assert.equal(response.status, 204);
    assert.equal(response.headers.get('access-control-allow-origin'), '*');
  });
});
