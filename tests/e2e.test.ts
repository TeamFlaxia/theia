import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { StreamEvent } from '../src/lib/core/types.ts';
import { createDeps } from '../src/lib/server/compose.ts';
import { handleApi } from '../src/lib/server/handler.ts';

function parseSse(body: string): StreamEvent[] {
  return body
    .split('\n\n')
    .map((chunk) => chunk.trim())
    .filter(Boolean)
    .map((chunk) => chunk.split('\n').find((line) => line.startsWith('data:')))
    .filter((line): line is string => Boolean(line))
    .map((line) => JSON.parse(line.slice(5).trim()));
}

function chat(origin = 'https://app.example.com'): Request {
  return new Request('http://localhost/api/chat', {
    method: 'POST',
    headers: { 'content-type': 'application/json', origin },
    body: JSON.stringify({ messages: [{ role: 'user', content: 'hello' }] }),
  });
}

describe('E2E: HTTP -> Crowd adapter -> SSE', () => {
  it('streams a Crowd result through the portable handler', async () => {
    const originalFetch = globalThis.fetch;
    let submits = 0;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/crowd/tasks')) {
        submits += 1;
        return new Response(JSON.stringify({ taskId: 'task_e2e' }), { status: 200 });
      }
      return new Response(
        JSON.stringify({ status: 'done', result: { output: 'distributed answer' } }),
        { status: 200 },
      );
    }) as typeof fetch;

    try {
      const deps = createDeps({
        THEIA_INFERENCE_MODE: 'crowd',
        CROWD_ORCHESTRATOR_URL: 'https://crowd.example.com',
        CROWD_API_KEY: 'k',
        THEIA_CROWD_POLL_MS: '1',
        THEIA_CROWD_MAX_POLL_MS: '2',
      });
      const response = await handleApi(chat(), deps);
      assert.equal(response.status, 200);
      assert.equal(response.headers.get('access-control-allow-origin'), '*');
      const events = parseSse(await response.text());
      assert.equal(events[0].type, 'meta');
      assert.equal(events.at(-1)?.type, 'done');
      const text = events
        .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
        .map((event) => event.token)
        .join('');
      assert.equal(text, 'distributed answer');
      assert.equal(submits, 1);
      assert.equal(deps.inference.mode, 'crowd');

      const health = await handleApi(new Request('http://localhost/api/health'), deps);
      const body = (await health.json()) as Record<string, unknown>;
      assert.equal(body.degraded, false);
      assert.equal(body.inference, 'crowd');
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('falls back to demo end-to-end and reports degradation', async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response('secret upstream detail', { status: 500 })) as typeof fetch;
    try {
      const deps = createDeps({
        THEIA_INFERENCE_MODE: 'crowd',
        CROWD_ORCHESTRATOR_URL: 'https://crowd.example.com',
        CROWD_API_KEY: 'k',
        THEIA_DEMO_DELAY_MS: '0',
      });
      const response = await handleApi(chat(), deps);
      const events = parseSse(await response.text());
      assert.equal(events[0].type, 'meta');
      if (events[0].type === 'meta') {
        assert.equal(events[0].meta.engine, 'demo');
        assert.match(events[0].meta.notice ?? '', /crowd_unavailable/);
        assert.ok(!JSON.stringify(events).includes('secret upstream detail'));
      }
      assert.equal(deps.inference.mode, 'demo');
      const health = await handleApi(new Request('http://localhost/api/health'), deps);
      assert.equal(((await health.json()) as Record<string, unknown>).degraded, true);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});
