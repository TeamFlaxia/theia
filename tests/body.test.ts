import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { readJsonBounded } from '../src/lib/server/body.ts';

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
