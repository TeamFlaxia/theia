import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CrowdSubscription, type SocketLike } from '../src/lib/adapters/crowd/subscribe.ts';

class FakeSocket implements SocketLike {
  sent: string[] = [];
  closed = false;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: ((error: unknown) => void) | null = null;
  readonly url: string;
  readonly protocols?: string | string[];
  constructor(url: string, protocols?: string | string[]) {
    this.url = url;
    this.protocols = protocols;
  }
  send(data: string) {
    this.sent.push(data);
  }
  close() {
    this.closed = true;
    this.onclose?.();
  }
  emit(payload: unknown) {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

function subscription(factory: (url: string, protocols?: string | string[]) => SocketLike) {
  let socket: FakeSocket | undefined;
  const instance = new CrowdSubscription({
    baseUrl: 'https://crowd.example.com',
    apiKey: 'k',
    createSocket: (url, protocols) => {
      socket = factory(url, protocols) as FakeSocket;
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
  it('uses the subscribe handshake with the short-lived token', async () => {
    const holder = subscription((url, protocols) => new FakeSocket(url, protocols));
    const { instance } = holder;
    const promise = instance.collect('tok_123', new AbortController().signal);
    const socket = holder.socket;
    assert.equal(socket.url, 'https://crowd.example.com/crowd/subscribe?token=tok_123');
    assert.deepEqual(socket.protocols, ['flaxia-subscribe-v1', 'bearer.k']);
    socket.emit({ type: 'done' });
    assert.equal(await promise, '');
  });

  it('streams tokens and acknowledges every sequence', async () => {
    const holder = subscription((url, protocols) => new FakeSocket(url, protocols));
    const { instance } = holder;
    const promise = instance.collect('tok_1', new AbortController().signal);
    const socket = holder.socket;
    socket.emit({ type: 'token', token: ' hel', sequence: 1 });
    socket.emit({ type: 'token', token: 'lo', sequence: 2 });
    socket.emit({ type: 'done' });
    assert.equal(await promise, ' hello');
    assert.deepEqual(socket.sent, [
      JSON.stringify({ type: 'ack', sequence: 1 }),
      JSON.stringify({ type: 'ack', sequence: 2 }),
    ]);
    assert.equal(socket.closed, true);
  });

  it('rejects on an error event and closes the socket', async () => {
    const holder = subscription((url, protocols) => new FakeSocket(url, protocols));
    const { instance } = holder;
    const promise = instance.collect('tok_1', new AbortController().signal);
    const socket = holder.socket;
    socket.emit({ type: 'error', message: 'task failed' });
    await assert.rejects(() => promise, /task failed/);
    assert.equal(socket.closed, true);
  });

  it('closes on caller abort', async () => {
    const controller = new AbortController();
    const holder = subscription((url, protocols) => new FakeSocket(url, protocols));
    const { instance } = holder;
    const promise = instance.collect('tok_1', controller.signal);
    const socket = holder.socket;
    controller.abort();
    await assert.rejects(() => promise, /aborted/);
    assert.equal(socket.closed, true);
  });

  it('ignores unknown events and non-string tokens', async () => {
    const holder = subscription((url, protocols) => new FakeSocket(url, protocols));
    const { instance } = holder;
    const promise = instance.collect('tok_1', new AbortController().signal);
    const socket = holder.socket;
    socket.emit({ type: 'reset' });
    socket.emit({ type: 'token', token: 42, sequence: 1 });
    socket.emit({ type: 'done' });
    assert.equal(await promise, '');
    assert.deepEqual(socket.sent, []);
  });
});
