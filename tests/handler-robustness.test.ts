import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { buildSwarmMeta } from '../src/lib/core/demo.ts';
import type { ChatRequest, StreamEvent } from '../src/lib/core/types.ts';
import type { InferencePort } from '../src/lib/ports/inference.ts';
import type { TheiaDeps } from '../src/lib/server/compose.ts';
import { handleApi } from '../src/lib/server/handler.ts';

let seen: ChatRequest | undefined;

function stub(overrides: Partial<InferencePort> = {}): InferencePort {
  return {
    mode: 'demo',
    model: 'theia-demo-2b',
    async *stream(request: ChatRequest) {
      seen = request;
      yield { type: 'meta', meta: buildSwarmMeta({ model: 'theia-demo-2b' }) };
      yield { type: 'token', token: 'ok' };
      yield { type: 'done', usage: { steps: 1, tokens: 1 } };
    },
    ...overrides,
  };
}

function deps(overrides: Partial<TheiaDeps> = {}): TheiaDeps {
  return { inference: stub(), requestedMode: 'demo', version: '0.1.0', ...overrides };
}

function post(body: string | undefined, headers: Record<string, string> = {}): Request {
  return new Request('http://localhost/api/chat', {
    method: 'POST',
    headers: { 'content-type': 'application/json', ...headers },
    body,
  });
}

function events(body: string): StreamEvent[] {
  return body
    .split('\n\n')
    .map((chunk) => chunk.trim())
    .filter(Boolean)
    .map((chunk) => chunk.split('\n').find((line) => line.startsWith('data:')))
    .filter((line): line is string => Boolean(line))
    .map((line) => JSON.parse(line.slice(5).trim()));
}

const validBody = JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] });

describe('handler hardening', () => {
  it('rejects a missing or wrong content-type with 415', async () => {
    const missing = await handleApi(
      new Request('http://localhost/api/chat', { method: 'POST', body: validBody }),
      deps(),
    );
    assert.equal(missing.status, 415);

    const wrong = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'POST',
        headers: { 'content-type': 'text/plain' },
        body: validBody,
      }),
      deps(),
    );
    assert.equal(wrong.status, 415);
  });

  it('rejects an oversized real body even when content-length lies', async () => {
    const body = 'x'.repeat(300_000);
    const response = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'content-length': '1' },
        body,
      }),
      deps(),
    );
    assert.equal(response.status, 413);
  });

  it('clamps maxSteps and rejects an invalid model id', async () => {
    const response = await handleApi(
      post(
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          maxSteps: 1e9,
          model: 'ok-model',
        }),
      ),
      deps(),
    );
    assert.equal(response.status, 200);
    await response.text();
    assert.equal(seen?.maxSteps, 256);

    const invalid = await handleApi(
      post(
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          model: '<script>',
        }),
      ),
      deps(),
    );
    assert.equal(invalid.status, 400);
  });

  it('does not leak internal errors into the SSE stream', async () => {
    const response = await handleApi(
      post(validBody),
      deps({
        inference: {
          mode: 'crowd',
          model: 'm',
          async *stream() {
            throw new Error('connect 10.0.0.5:8788 at /secret/path');
            // biome-ignore lint/correctness/noUnreachable: generator shape
            yield { type: 'done' };
          },
        },
      }),
    );
    const parsed = events(await response.text());
    const error = parsed.find((event) => event.type === 'error');
    assert.ok(error && error.type === 'error');
    assert.equal(error.message, 'crowd_unavailable');
    assert.ok(!JSON.stringify(parsed).includes('10.0.0.5'));
  });

  it('reports degradation when crowd was requested but demo is serving', async () => {
    const response = await handleApi(
      new Request('http://localhost/api/health'),
      deps({ requestedMode: 'crowd' }),
    );
    const body = (await response.json()) as Record<string, unknown>;
    assert.equal(body.degraded, true);
    assert.equal(body.inference, 'demo');
  });

  it('honors a configured origin allowlist', async () => {
    const withAllow = deps({ allowedOrigin: 'https://app.example.com' });
    const allowed = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'OPTIONS',
        headers: { origin: 'https://app.example.com' },
      }),
      withAllow,
    );
    assert.equal(allowed.headers.get('access-control-allow-origin'), 'https://app.example.com');

    const denied = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'OPTIONS',
        headers: { origin: 'https://evil.example.com' },
      }),
      withAllow,
    );
    assert.equal(denied.headers.get('access-control-allow-origin'), null);
  });

  it('allows origin-less GET health checks but blocks cross-site writes', async () => {
    const withAllow = deps({ allowedOrigin: 'https://app.example.com' });

    // 同一オリジンのブラウザ GET / 監視は Origin を送らないため許可されるべき。
    const health = await handleApi(new Request('http://localhost/api/health'), withAllow);
    assert.equal(health.status, 200);
    assert.equal(((await health.json()) as { ok: boolean }).ok, true);

    const head = await handleApi(
      new Request('http://localhost/api/health', { method: 'HEAD' }),
      withAllow,
    );
    assert.notEqual(head.status, 403);

    // Origin のない POST と不一致 Origin は引き続き拒否する。
    const postWithoutOrigin = await handleApi(post(validBody), withAllow);
    assert.equal(postWithoutOrigin.status, 403);
    const crossSitePost = await handleApi(
      post(validBody, { origin: 'https://evil.example.com' }),
      withAllow,
    );
    assert.equal(crossSitePost.status, 403);
    const crossSiteGet = await handleApi(
      new Request('http://localhost/api/health', {
        headers: { origin: 'https://evil.example.com' },
      }),
      withAllow,
    );
    assert.equal(crossSiteGet.status, 403);

    // 一致する Origin の読み取りと書き込みは成功する。
    const allowedGet = await handleApi(
      new Request('http://localhost/api/health', {
        headers: { origin: 'https://app.example.com' },
      }),
      withAllow,
    );
    assert.equal(allowedGet.status, 200);
    const allowedPost = await handleApi(
      post(validBody, { origin: 'https://app.example.com' }),
      withAllow,
    );
    assert.equal(allowedPost.status, 200);
    await allowedPost.text();
  });

  it('sanitizes an error event emitted by the inference port', async () => {
    const response = await handleApi(
      post(validBody),
      deps({
        inference: {
          mode: 'crowd',
          model: 'm',
          async *stream() {
            yield { type: 'error', message: 'Bearer sk-secret 10.0.0.5 /secret/path' };
          },
        },
      }),
    );
    const body = await response.text();
    assert.ok(!body.includes('sk-secret'));
    assert.ok(!body.includes('10.0.0.5'));
    const parsed = events(body);
    assert.equal(parsed[0].type, 'error');
    if (parsed[0].type === 'error') assert.equal(parsed[0].message, 'internal_error');
  });

  it('rejects application/jsonp and rejects unsafe conversation ids', async () => {
    const wrong = await handleApi(
      new Request('http://localhost/api/chat', {
        method: 'POST',
        headers: { 'content-type': 'application/jsonp' },
        body: validBody,
      }),
      deps(),
    );
    assert.equal(wrong.status, 415);

    const bad = await handleApi(
      post(
        JSON.stringify({
          messages: [{ role: 'user', content: 'hi' }],
          conversationId: 'x'.repeat(129),
        }),
      ),
      deps(),
    );
    assert.equal(bad.status, 400);
  });

  it('returns 405 for a known path with the wrong method', async () => {
    const response = await handleApi(new Request('http://localhost/api/chat'), deps());
    assert.equal(response.status, 405);
    assert.equal(response.headers.get('allow'), 'POST, OPTIONS');
  });

  it('keeps SSE framing safe for tokens containing newlines', async () => {
    const response = await handleApi(
      post(validBody),
      deps({
        inference: {
          mode: 'demo',
          model: 'm',
          async *stream() {
            yield { type: 'token', token: 'a\nb\n\nc' } as StreamEvent;
            yield { type: 'done' };
          },
        },
      }),
    );
    const lines = (await response.text())
      .split('\n\n')
      .filter((chunk) => chunk.startsWith('data:'));
    assert.equal(lines.length, 2);
    assert.equal(JSON.parse(lines[0].slice(6)).token, 'a\nb\n\nc');
  });
});
