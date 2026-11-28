import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { describe, it } from 'node:test';
import { BodyTooLargeError } from '../server/http-adapter.ts';
import { apiFailure } from '../src/lib/server/http-error.ts';
import { apiMiddleware } from '../vite.config.ts';

class FakeRequest extends EventEmitter {
  url = '/api/chat';
  method = 'POST';
  headers: Record<string, string> = {
    host: 'localhost:3100',
    'content-type': 'application/json',
  };
  complete = false;
  async *[Symbol.asyncIterator]() {
    yield Buffer.from('{"messages":[]}');
  }
}

class FakeResponse extends EventEmitter {
  statusCode = 200;
  headersSent = false;
  writableEnded = false;
  destroyed = false;
  chunks: Buffer[] = [];
  body = '';
  private headers: Record<string, string> = {};
  private resolveFinished!: () => void;
  readonly finished = new Promise<void>((resolve) => {
    this.resolveFinished = resolve;
  });

  setHeader(key: string, value: string) {
    this.headers[key] = value;
  }
  getHeader(key: string) {
    return this.headers[key];
  }
  write(chunk: Buffer) {
    this.headersSent = true;
    this.chunks.push(chunk);
    return true;
  }
  end(chunk?: string) {
    if (typeof chunk === 'string') this.body += chunk;
    this.writableEnded = true;
    this.resolveFinished();
  }
  destroy() {
    this.destroyed = true;
  }
}

describe('apiFailure', () => {
  it('keeps a meaningful error status while sanitizing the body', () => {
    const failure = apiFailure('dev_api', new BodyTooLargeError());
    assert.equal(failure.status, 413);
    assert.deepEqual(JSON.parse(failure.body), { error: 'dev_api_failed' });
    assert.ok(!failure.body.includes('too large'));
  });

  it('falls back to 500 for unknown errors and unusable statuses', () => {
    for (const error of [
      new Error('secret 10.0.0.5 at /secret'),
      { status: 200 },
      { status: 999 },
      undefined,
    ]) {
      const failure = apiFailure('preview_api', error);
      assert.equal(failure.status, 500);
      assert.deepEqual(JSON.parse(failure.body), { error: 'preview_api_failed' });
      assert.ok(!failure.body.includes('secret'));
    }
  });
});

describe('Vite dev/preview API middleware', () => {
  it('returns 413 (not 500) when the adapter rejects an oversized body', async () => {
    const req = new FakeRequest();
    req.headers['content-length'] = '300000';
    const res = new FakeResponse();
    apiMiddleware(req as never, res as never, () => {}, 'dev_api');
    await res.finished;

    assert.equal(res.statusCode, 413);
    assert.deepEqual(JSON.parse(res.body), { error: 'dev_api_failed' });
  });

  it('never leaks an internal error message from the middleware catch', async () => {
    class Failing extends FakeRequest {
      async *[Symbol.asyncIterator]() {
        throw new Error('connect 10.0.0.5 at /secret/path');
        // biome-ignore lint/correctness/noUnreachable: generator shape
        yield Buffer.from('');
      }
    }
    const res = new FakeResponse();
    apiMiddleware(new Failing() as never, res as never, () => {}, 'preview_api');
    await res.finished;

    assert.equal(res.statusCode, 500);
    assert.deepEqual(JSON.parse(res.body), { error: 'preview_api_failed' });
    assert.ok(!res.body.includes('10.0.0.5'));
    assert.ok(!res.body.includes('secret'));
  });

  it('passes non-API requests to the next middleware', () => {
    const req = new FakeRequest();
    req.url = '/';
    const res = new FakeResponse();
    let nextCalled = false;
    apiMiddleware(
      req as never,
      res as never,
      () => {
        nextCalled = true;
      },
      'dev_api',
    );
    assert.equal(nextCalled, true);
  });
});
