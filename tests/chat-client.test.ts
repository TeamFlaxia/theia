import assert from 'node:assert/strict';
import { afterEach, describe, it } from 'node:test';
import { streamChat } from '../src/lib/chat/client.ts';

function sseResponse(events: unknown[]): Response {
  const body = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

describe('streamChat token snapshots', () => {
  const originalFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it('forwards snapshots so a revised span replaces the displayed text', async () => {
    globalThis.fetch = (async () =>
      sseResponse([
        { type: 'token', token: 'WORD', snapshot: 'WORD' },
        { type: 'token', token: '1', snapshot: 'WORD1' },
        { type: 'token', token: '2', snapshot: 'WORD2' },
        { type: 'done', usage: { steps: 1, tokens: 2 } },
      ])) as typeof fetch;

    const seen: Array<{ token: string; snapshot?: string }> = [];
    // store.svelte.ts と同じ折り込み。
    let content = '';
    await streamChat(
      [{ role: 'user', content: 'hi' }],
      {
        onMeta: () => {},
        onToken: (token, snapshot) => {
          seen.push({ token, snapshot });
          content = snapshot ?? content + token;
        },
        onDone: () => {},
        onError: (message) => {
          throw new Error(message);
        },
      },
      new AbortController().signal,
    );

    assert.deepEqual(seen, [
      { token: 'WORD', snapshot: 'WORD' },
      { token: '1', snapshot: 'WORD1' },
      { token: '2', snapshot: 'WORD2' },
    ]);
    assert.equal(content, 'WORD2', 'the old revision must not remain in the message');
  });

  it('appends plain tokens so non-ensemble engines stream as before', async () => {
    globalThis.fetch = (async () =>
      sseResponse([
        { type: 'token', token: 'Hel' },
        { type: 'token', token: 'lo' },
        { type: 'done', usage: { steps: 1, tokens: 2 } },
      ])) as typeof fetch;

    let content = '';
    await streamChat(
      [{ role: 'user', content: 'hi' }],
      {
        onMeta: () => {},
        onToken: (token, snapshot) => {
          content = snapshot ?? content + token;
        },
        onDone: () => {},
        onError: (message) => {
          throw new Error(message);
        },
      },
      new AbortController().signal,
    );
    assert.equal(content, 'Hello');
  });
});
