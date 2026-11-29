import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { StreamEvent } from '../src/lib/core/types.ts';
import type { InferencePort } from '../src/lib/ports/inference.ts';
import { createDeps } from '../src/lib/server/compose.ts';
import { handleApi } from '../src/lib/server/handler.ts';

const crowdEnv = {
  THEIA_INFERENCE_MODE: 'crowd',
  CROWD_ORCHESTRATOR_URL: 'https://crowd.example.com',
  CROWD_API_KEY: 'k',
  THEIA_DEMO_DELAY_MS: '0',
};

function chat(): Request {
  return new Request('http://localhost/api/chat', {
    method: 'POST',
    headers: { 'content-type': 'application/json', origin: 'https://app.example.com' },
    body: JSON.stringify({ messages: [{ role: 'user', content: 'hello' }] }),
  });
}

function parseSse(body: string): StreamEvent[] {
  return body
    .split('\n\n')
    .map((chunk) => chunk.trim())
    .filter(Boolean)
    .map((chunk) => chunk.split('\n').find((line) => line.startsWith('data:')))
    .filter((line): line is string => Boolean(line))
    .map((line) => JSON.parse(line.slice(5).trim()));
}

async function collect(port: InferencePort): Promise<StreamEvent[]> {
  const out: StreamEvent[] = [];
  for await (const event of port.stream(
    { messages: [{ role: 'user', content: 'hello' }] },
    new AbortController().signal,
  )) {
    out.push(event);
  }
  return out;
}

describe('crowd mode never substitutes demo', () => {
  it('emits only a sanitized error when Crowd is not configured', async () => {
    const deps = createDeps({ THEIA_INFERENCE_MODE: 'crowd', THEIA_DEMO_DELAY_MS: '0' });
    assert.equal(deps.inference.mode, 'crowd');
    assert.deepEqual(await collect(deps.inference), [
      { type: 'error', message: 'crowd_unavailable' },
    ]);
  });

  it('emits no demo meta, tokens or notice for an invalid Crowd configuration', async () => {
    const deps = createDeps({ ...crowdEnv, CROWD_ORCHESTRATOR_URL: 'http://crowd.example.com' });
    assert.equal(deps.inference.mode, 'crowd');
    assert.equal(deps.degradedReason, 'crowd_config_invalid');
    const events = await collect(deps.inference);
    assert.deepEqual(events, [{ type: 'error', message: 'crowd_unavailable' }]);
    assert.ok(!JSON.stringify(events).includes('demo'));
  });

  it('surfaces a runtime Crowd failure as an error event with no demo text', async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response('secret upstream detail', { status: 500 })) as typeof fetch;
    try {
      const deps = createDeps(crowdEnv);
      const response = await handleApi(chat(), deps);
      const events = parseSse(await response.text());
      assert.deepEqual(events, [{ type: 'error', message: 'crowd_unavailable' }]);
      assert.equal(deps.inference.mode, 'crowd');
      const health = await handleApi(new Request('http://localhost/api/health'), deps);
      const body = (await health.json()) as Record<string, unknown>;
      assert.equal(body.degraded, true);
      assert.equal(body.reason, 'crowd_unavailable');
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('uses the demo engine only when demo is explicitly selected', async () => {
    const deps = createDeps({ ...crowdEnv, THEIA_INFERENCE_MODE: 'demo' });
    assert.equal(deps.requestedMode, 'demo');
    assert.equal(deps.inference.mode, 'demo');
    const events = await collect(deps.inference);
    assert.equal(events[0].type, 'meta');
    assert.ok(events.some((event) => event.type === 'token'));
    assert.ok(events.some((event) => event.type === 'done'));
  });
});
