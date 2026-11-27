import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { describe, it } from 'node:test';
import { sendWebResponse, toWebRequest } from '../server/http-adapter.ts';

class FakeRequest extends EventEmitter {
  url = '/api/chat';
  method = 'POST';
  headers = { host: 'localhost:3100', 'content-type': 'application/json' };
  complete = false;
  async *[Symbol.asyncIterator]() {
    yield Buffer.from('{"messages":[]}');
  }
}

class FakeResponse extends EventEmitter {
  statusCode = 200;
  private headers: Record<string, string> = {};
  chunks: Buffer[] = [];
  setHeader(key: string, value: string) {
    this.headers[key] = value;
  }
  getHeader(key: string) {
    return this.headers[key];
  }
  write(chunk: Buffer) {
    if (this.failWrites) throw new Error('client gone');
    this.chunks.push(chunk);
    return true;
  }
  end() {
    this.writableEnded = true;
  }
  failWrites = false;
  writableEnded = false;
}

describe('toWebRequest', () => {
  it('wires client aborts into the Request signal', async () => {
    const req = new FakeRequest();
    const request = await toWebRequest(req as any, 'http://localhost:3100');
    assert.equal(request.signal.aborted, false);
    req.emit('aborted');
    assert.equal(request.signal.aborted, true);
  });

  it('aborts when the response closes before it is finished', async () => {
    const req = new FakeRequest();
    const res = new FakeResponse();
    const request = await toWebRequest(req as any, 'http://localhost:3100', res as any);
    res.writableEnded = false;
    res.emit('close');
    assert.equal(request.signal.aborted, true);
  });

  it('rejects a body larger than the shared limit', async () => {
    class Huge extends FakeRequest {
      async *[Symbol.asyncIterator]() {
        yield Buffer.alloc(300_000, 1);
      }
    }
    await assert.rejects(() => toWebRequest(new Huge() as any, 'http://localhost:3100'));
  });
});

describe('sendWebResponse', () => {
  it('closes the response after streaming a body', async () => {
    const res = new FakeResponse();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('abc'));
        controller.close();
      },
    });
    await sendWebResponse(res as any, new Response(body));
    assert.equal(res.writableEnded, true);
    assert.equal(Buffer.concat(res.chunks).toString(), 'abc');
  });
  it('cancels the reader when writing fails', async () => {
    let cancelled = false;
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('data'));
      },
      cancel() {
        cancelled = true;
      },
    });
    const response = new Response(body);
    const res = new FakeResponse();
    res.failWrites = true;
    await assert.rejects(() => sendWebResponse(res as any, response));
    assert.equal(cancelled, true);
  });
});
