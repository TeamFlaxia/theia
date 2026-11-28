import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { readJsonBounded, readTextBounded } from '../src/lib/server/body.ts';

function request(
  body: string | Uint8Array | undefined,
  headers: Record<string, string> = {},
): Request {
  return new Request('http://localhost/api/chat', {
    method: 'POST',
    headers,
    body: body as BodyInit | undefined,
  });
}

describe('readJsonBounded', () => {
  it('parses a small JSON body', async () => {
    const result = await readJsonBounded(
      request('{"messages":[{"role":"user","content":"hi"}]}'),
      1024,
    );
    assert.equal(result.ok, true);
    if (result.ok) assert.equal((result.value as any).messages.length, 1);
  });

  it('enforces the real byte count, not content-length', async () => {
    const payload = 'x'.repeat(2000);
    const result = await readJsonBounded(request(payload, { 'content-length': '1' }), 1024);
    assert.deepEqual(result, { ok: false, status: 413, error: 'payload_too_large' });
  });

  it('stops reading once the limit is exceeded', async () => {
    let pulled = 0;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        pulled += 1;
        controller.enqueue(new TextEncoder().encode('x'.repeat(600)));
      },
    });
    const req = new Request('http://localhost/api/chat', {
      method: 'POST',
      body: stream,
      duplex: 'half',
    } as RequestInit);
    const result = await readJsonBounded(req, 1024);
    assert.equal(result.ok, false);
    assert.equal(pulled, 2, 'must not drain an unbounded body');
  });

  it('rejects malformed JSON with 400', async () => {
    const result = await readJsonBounded(request('not json'), 1024);
    assert.deepEqual(result, { ok: false, status: 400, error: 'invalid_json' });
  });

  it('rejects a missing body with 400', async () => {
    const result = await readJsonBounded(request(undefined), 1024);
    assert.deepEqual(result, { ok: false, status: 400, error: 'invalid_json' });
  });
});

describe('readTextBounded', () => {
  it('reads a response stream up to the byte limit', async () => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('{"ok":'));
        controller.enqueue(new TextEncoder().encode('true}'));
        controller.close();
      },
    });
    assert.deepEqual(await readTextBounded(body, 1024), { ok: true, text: '{"ok":true}' });
  });

  it('cancels an oversized response stream instead of draining it', async () => {
    let pulls = 0;
    let cancelled = false;
    const chunk = new TextEncoder().encode('x'.repeat(600));
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        pulls += 1;
        controller.enqueue(chunk);
      },
      cancel() {
        cancelled = true;
      },
    });
    const result = await readTextBounded(body, 1024);
    assert.deepEqual(result, { ok: false, status: 413, error: 'payload_too_large' });
    assert.equal(pulls, 2, 'must stop pulling as soon as the limit is exceeded');
    assert.equal(cancelled, true);
  });

  it('can be interrupted by a guard promise', async () => {
    let rejectGuard!: (error: Error) => void;
    const guard = new Promise<never>((_resolve, reject) => {
      rejectGuard = reject;
    });
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        controller.enqueue(new TextEncoder().encode('x'));
      },
    });
    const pending = readTextBounded(body, 1024, guard);
    rejectGuard(new Error('deadline'));
    await assert.rejects(() => pending, /deadline/);
  });
});
