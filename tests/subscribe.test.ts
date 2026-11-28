import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CrowdSubscription, type SocketLike } from '../src/lib/adapters/crowd/subscribe.ts';

class FakeSocket implements SocketLike {
  sent: string[] = [];
  closed = false;
  readonly url: string;
  readonly protocols?: string | string[];
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: ((error: unknown) => void) | null = null;
  constructor(url: string, protocols?: string | string[]) {
    this.url = url;
    this.protocols = protocols;
  }
  send(data: string) {
    this.sent.push(data);
  }
  close() {
    this.closed = true;
  }
  emit(payload: unknown) {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

function holder(options: { firstEventTimeoutMs?: number; timeoutMs?: number } = {}) {
  let socket: FakeSocket | undefined;
  const instance = new CrowdSubscription({
    baseUrl: 'https://crowd.example.com/crowd/',
    firstEventTimeoutMs: options.firstEventTimeoutMs ?? 50,
    timeoutMs: options.timeoutMs,
    createSocket: (url, protocols) => {
      socket = new FakeSocket(url, protocols);
      return socket;
    },
  });
  return {
    instance,
    get socket() {
      return socket!;
    },
  };
}

describe('CrowdSubscription', () => {
  it('uses wss URL with taskId and bearer subscribeToken in protocols', async () => {
    const h = holder();
    const promise = h.instance.collect('task_1', 'aaa.bbb', new AbortController().signal);
    assert.equal(h.socket.url, 'wss://crowd.example.com/crowd/subscribe?taskId=task_1');
    assert.deepEqual(h.socket.protocols, ['flaxia-subscribe-v1', 'bearer.aaa.bbb']);
    h.socket.onopen?.();
    assert.deepEqual(h.socket.sent, [JSON.stringify({ type: 'flow-control', version: 1 })]);
    h.socket.emit({ type: 'done', result: { expertCount: 2 } });
    assert.deepEqual(await promise, { text: '', meta: { expertCount: 2 } });
  });

  it('streams tokens, acknowledges sequences and rejects duplicates', async () => {
    const h = holder();
    const promise = h.instance.collect('task_1', 'a.b', new AbortController().signal);
    h.socket.emit({ type: 'token', token: ' hel', sequence: 1 });
    h.socket.emit({ type: 'token', token: ' hel', sequence: 1 });
    h.socket.emit({ type: 'token', token: 'lo', sequence: 2 });
    h.socket.emit({ type: 'done' });
    assert.equal((await promise).text, ' hello');
    assert.deepEqual(h.socket.sent, [
      JSON.stringify({ type: 'ack', sequence: 1 }),
      JSON.stringify({ type: 'ack', sequence: 2 }),
    ]);
  });

  it('clears text on reset and reports Worker error field', async () => {
    const h = holder();
    const promise = h.instance.collect('task_1', 'a.b', new AbortController().signal);
    h.socket.emit({ type: 'token', token: 'old', sequence: 1 });
    h.socket.emit({ type: 'reset', epoch: 2 });
    h.socket.emit({ type: 'error', error: 'task failed' });
    await assert.rejects(() => promise, /task failed/);
    assert.equal(h.socket.closed, true);
  });

  it('times out a silent socket', async () => {
    const h = holder();
    await assert.rejects(
      () => h.instance.collect('task_1', 'a.b', new AbortController().signal),
      /first_event_timeout/,
    );
    assert.equal(h.socket.closed, true);
  });

  it('rejects an invalid token without creating a socket', async () => {
    const h = holder();
    await assert.rejects(
      () => h.instance.collect('task_1', 'bad token', new AbortController().signal),
      /invalid_subscribe_token/,
    );
    assert.equal(h.socket, undefined);
  });

  it('does not let an unknown frame stop the first-event timer', async () => {
    const h = holder();
    const junk = setTimeout(() => h.socket.emit({ type: 'heartbeat', value: 1 }), 5);
    try {
      await assert.rejects(
        () => h.instance.collect('task_1', 'a.b', new AbortController().signal),
        /first_event_timeout/,
      );
    } finally {
      clearTimeout(junk);
    }
    assert.equal(h.socket.closed, true);
  });

  it('keeps flow-control acks working when unknown frames arrive first', async () => {
    const h = holder();
    const promise = h.instance.collect('task_1', 'a.b', new AbortController().signal);
    h.socket.onopen?.();
    h.socket.emit({ type: 'heartbeat' });
    h.socket.emit({ type: 'token', token: ' hi', sequence: 1 });
    h.socket.emit({ type: 'done' });
    assert.equal((await promise).text, ' hi');
    assert.deepEqual(h.socket.sent, [
      JSON.stringify({ type: 'flow-control', version: 1 }),
      JSON.stringify({ type: 'ack', sequence: 1 }),
    ]);
  });

  it('enforces the overall timeout even when known frames keep arriving', async () => {
    const h = holder({ firstEventTimeoutMs: 25, timeoutMs: 90 });
    const startedAt = performance.now();
    const promise = h.instance.collect('task_1', 'a.b', new AbortController().signal);
    let sequence = 0;
    const interval = setInterval(() => {
      sequence += 1;
      h.socket.emit({ type: 'token', token: 'x', sequence });
    }, 5);
    try {
      await assert.rejects(() => promise, /subscribe_timeout/);
    } finally {
      clearInterval(interval);
    }
    assert.ok(performance.now() - startedAt < 500, 'must not wait forever for `done`');
    assert.equal(h.socket.closed, true);
  });

  it('honors an explicit caller deadline instead of the configured timeout', async () => {
    const h = holder({ firstEventTimeoutMs: 10, timeoutMs: 5_000 });
    const deadline = performance.now() + 60;
    const promise = h.instance.collect('task_1', 'a.b', new AbortController().signal, deadline);
    let sequence = 0;
    const interval = setInterval(() => {
      sequence += 1;
      h.socket.emit({ type: 'token', token: 'x', sequence });
    }, 5);
    try {
      await assert.rejects(() => promise, /subscribe_timeout/);
    } finally {
      clearInterval(interval);
    }
    assert.ok(performance.now() < deadline + 500);
  });
});
