import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CrowdInference } from '../src/lib/adapters/crowd/crowd-inference.ts';
import type { ChatRequest, StreamEvent } from '../src/lib/core/types.ts';

const request: ChatRequest = { messages: [{ role: 'user', content: 'hi' }] };

type FetchImpl = (input: string, init?: RequestInit) => Promise<Response>;

function adapter(fetchImpl: FetchImpl, overrides: Record<string, unknown> = {}): CrowdInference {
  return new CrowdInference({
    baseUrl: 'https://crowd.example.com',
    apiKey: 'secret',
    fetchImpl: fetchImpl as never,
    pollIntervalMs: 1,
    maxPollIntervalMs: 4,
    timeoutMs: 500,
    ...overrides,
  });
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

async function collect(
  adapter: CrowdInference,
  signal: AbortSignal = new AbortController().signal,
): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  for await (const event of adapter.stream(request, signal)) events.push(event);
  return events;
}

describe('CrowdInference first-event budget', () => {
  it('uses the long production default when no first-event budget is configured', () => {
    const fallback = new CrowdInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'secret',
      timeoutMs: 600_000,
    }) as unknown as { firstEventTimeoutMs: number };
    assert.equal(fallback.firstEventTimeoutMs, 300_000);
  });

  it('honors an explicitly configured first-event budget', () => {
    const configured = new CrowdInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'secret',
      timeoutMs: 600_000,
      firstEventTimeoutMs: 45_000,
    }) as unknown as { firstEventTimeoutMs: number };
    assert.equal(configured.firstEventTimeoutMs, 45_000);
  });
});

describe('CrowdInference submission', () => {
  it('sends a hardened request: https submit, redirect manual, interactive priority', async () => {
    let seen: RequestInit | undefined;
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        seen = init;
        return json({ taskId: 'task_1' });
      }
      return json({ status: 'done', result: { output: 'ok' } });
    };
    const events = await collect(adapter(fetchImpl));
    assert.equal(events[0].type, 'meta');
    assert.equal(events.at(-1)?.type, 'done');
    assert.equal(seen?.method, 'POST');
    assert.equal((seen as any).redirect, 'manual');
    assert.ok(seen?.signal, 'submit must carry an abort signal');
    const body = JSON.parse(String(seen?.body));
    assert.equal(body.priority, 3);
    assert.equal(body.payload.phase, 'generate');
    assert.equal(body.payload.steps, 32);
    assert.equal(body.payload.maxNewTokens, 64);
    assert.equal(body.payload.maxSteps, 128);
    assert.equal(new Headers(seen?.headers).get('authorization'), 'Bearer secret');
  });

  it('keeps an explicit maxSteps request override', async () => {
    let seen: RequestInit | undefined;
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        seen = init;
        return json({ taskId: 'task_override' });
      }
      return json({ status: 'done', result: { output: 'ok' } });
    };
    for await (const _event of adapter(fetchImpl).stream(
      { ...request, maxSteps: 32 },
      new AbortController().signal,
    )) {
      // drain
    }
    assert.equal(JSON.parse(String(seen?.body)).payload.maxSteps, 32);
  });

  it('rejects an unsafe task id without issuing a poll request', async () => {
    let polls = 0;
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: '..' });
      polls += 1;
      return json({ status: 'done' });
    };
    await assert.rejects(() => collect(adapter(fetchImpl)), /crowd_unavailable/);
    assert.equal(polls, 0);
  });

  it('treats a 302 submit response as crowd_unavailable without following it', async () => {
    let polls = 0;
    const fetchImpl: FetchImpl = async (url, init) => {
      assert.equal((init as RequestInit).redirect, 'manual');
      if (url.endsWith('/crowd/tasks')) {
        return new Response(null, {
          status: 302,
          headers: { location: 'https://attacker.example/steal' },
        });
      }
      polls += 1;
      return json({ status: 'done', result: { output: 'ok' } });
    };
    await assert.rejects(
      () => collect(adapter(fetchImpl)),
      (error: unknown) => {
        assert.equal((error as Error).message, 'crowd_unavailable');
        return true;
      },
    );
    assert.equal(polls, 0);
  });

  it('never leaks the upstream error body', async () => {
    const fetchImpl: FetchImpl = async () =>
      new Response('internal host 10.0.0.5:8788 stack', { status: 500 });
    await assert.rejects(
      () => collect(adapter(fetchImpl)),
      (error: unknown) => {
        assert.equal((error as Error).message, 'crowd_unavailable');
        return true;
      },
    );
  });

  it('aborts a hanging submit at the configured timeout', async () => {
    const fetchImpl: FetchImpl = (_url, init) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new Error('aborted')));
      });
    const started = Date.now();
    await assert.rejects(() => collect(adapter(fetchImpl, { timeoutMs: 20 })), /crowd_unavailable/);
    assert.ok(Date.now() - started < 1000);
  });
});

describe('CrowdInference polling', () => {
  it('polls until done and streams bounded text', async () => {
    let count = 0;
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ id: 'task_1' });
      count += 1;
      if (count < 3) return json({ status: 'processing' });
      return json({ status: 'done', result: { output: 'hello world' } });
    };
    const events = await collect(adapter(fetchImpl));
    const text = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.equal(text, 'hello world');
    assert.equal(count, 3);
    const done = events.at(-1);
    assert.equal(done?.type, 'done');
  });

  it('treats a 302 poll response as a terminal crowd_unavailable', async () => {
    let polls = 0;
    const fetchImpl: FetchImpl = async (url, init) => {
      assert.equal((init as RequestInit).redirect, 'manual');
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_redirect' });
      polls += 1;
      return new Response(null, {
        status: 302,
        headers: { location: 'https://attacker.example/steal' },
      });
    };
    await assert.rejects(() => collect(adapter(fetchImpl)), /crowd_unavailable/);
    assert.equal(polls, 1);
  });

  it('stops immediately when the caller aborts', async () => {
    const controller = new AbortController();
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_1' });
      controller.abort();
      return json({ status: 'processing' });
    };
    const events = await collect(adapter(fetchImpl), controller.signal);
    assert.deepEqual(events, []);
  });
});

describe('CrowdInference WebSocket subscribe', () => {
  it('uses token events instead of polling when a subscribeToken is returned', async () => {
    let polls = 0;
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks'))
        return json({ taskId: 'task_ws', subscribeToken: 'tok_ws' });
      polls += 1;
      return json({ status: 'done', result: { output: 'poll' } });
    };
    const socket = {
      url: '',
      onmessage: null as ((event: { data: string }) => void) | null,
      onclose: null as (() => void) | null,
      onerror: null as ((error: unknown) => void) | null,
      send() {},
      close() {},
    };
    const adapter = new CrowdInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      subscribe: true,
      createSocket: (url) => {
        socket.url = url;
        return socket;
      },
      pollIntervalMs: 1,
    });
    const pending = collect(adapter);
    // タスク投入が終わるのを待ってから WS イベントを送る。
    await new Promise((resolve) => setTimeout(resolve, 10));
    socket.onmessage?.({ data: JSON.stringify({ type: 'token', token: 'stream', sequence: 1 }) });
    socket.onmessage?.({ data: JSON.stringify({ type: 'done' }) });
    const events = await pending;
    const text = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.equal(text, 'stream');
    assert.equal(polls, 0);
  });

  it('honors the request deadline when a subscribe socket goes silent after one frame', async () => {
    let polls = 0;
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks'))
        return json({ taskId: 'task_quiet', subscribeToken: 'tok' });
      polls += 1;
      return json({ status: 'processing' });
    };
    const socket = {
      url: '',
      onmessage: null as ((event: { data: string }) => void) | null,
      onclose: null as (() => void) | null,
      onerror: null as ((error: unknown) => void) | null,
      send() {},
      close() {},
    };
    const adapter = new CrowdInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      subscribe: true,
      createSocket: () => socket,
      pollIntervalMs: 1,
      timeoutMs: 100,
      firstEventTimeoutMs: 500,
    });
    // 既知フレームを 1 回だけ送り、その後は完全に沈黙する上流。
    const firstFrame = setTimeout(() => {
      socket.onmessage?.({ data: JSON.stringify({ type: 'token', token: 'stream', sequence: 1 }) });
    }, 5);
    let guardTimer: ReturnType<typeof setTimeout> | undefined;
    const guard = new Promise<never>((_resolve, reject) => {
      guardTimer = setTimeout(() => reject(new Error('stream_hung')), 600);
    });
    try {
      // 旧実装では first-event タイマーが止まり、done を待って永遠にハングする。
      await assert.rejects(() => Promise.race([collect(adapter), guard]), /crowd_unavailable/);
    } finally {
      clearTimeout(firstFrame);
      clearTimeout(guardTimer);
    }
    assert.equal(polls, 0);
  });
});

describe('CrowdInference terminal errors', () => {
  it('fails immediately on a failed task instead of retrying to the deadline', async () => {
    let polls = 0;
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_fail' });
      polls += 1;
      return json({ status: 'failed', error: 'permanent' });
    };
    const started = Date.now();
    await assert.rejects(
      () => collect(adapter(fetchImpl, { timeoutMs: 5000 })),
      /crowd_unavailable/,
    );
    assert.equal(polls, 1);
    assert.ok(Date.now() - started < 1000);
  });
});

describe('CrowdInference usage reporting', () => {
  it('reports the node result steps instead of the request max Steps', async () => {
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_usage' });
      return json({
        status: 'done',
        result: { output: 'hello world', steps: 5, tokenCount: 7 },
      });
    };
    const events = await collect(adapter(fetchImpl));
    const done = events.at(-1);
    assert.equal(done?.type, 'done');
    if (done?.type !== 'done') return;
    assert.equal(done.usage?.steps, 5);
    assert.equal(done.usage?.tokens, 7);
  });

  it('falls back to the SSE chunk count for tokens when the node omits a token count', async () => {
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_usage_chunks' });
      return json({ status: 'done', result: { output: 'hello world', steps: 3 } });
    };
    const events = await collect(adapter(fetchImpl));
    const emitted = events.filter((event) => event.type === 'token').length;
    const done = events.at(-1);
    assert.equal(done?.type, 'done');
    if (done?.type !== 'done') return;
    assert.equal(done.usage?.steps, 3);
    assert.equal(done.usage?.tokens, emitted);
  });

  it('keeps an explicit maxSteps override as the fallback when the result has no steps', async () => {
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_usage_override' });
      return json({ status: 'done', result: { output: 'ok' } });
    };
    const events: StreamEvent[] = [];
    for await (const event of adapter(fetchImpl).stream(
      { ...request, maxSteps: 32 },
      new AbortController().signal,
    )) {
      events.push(event);
    }
    assert.equal(events.at(-1)?.type, 'done');
    const done = events.at(-1);
    if (done?.type !== 'done') return;
    assert.equal(done.usage?.steps, 32);
  });
});

describe('CrowdInference hedging', () => {
  it('submits N replicas and uses the first successful result', async () => {
    const submits: string[] = [];
    let polls = 0;
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        submits.push(String(init?.body));
        return json({ taskId: `task_${submits.length}` });
      }
      polls += 1;
      if (url.endsWith('task_1')) return json({ status: 'done', result: { output: 'fast' } });
      return json({ status: 'processing' });
    };
    const events = await collect(adapter(fetchImpl, { replicas: 2 }));
    const text = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.equal(text, 'fast');
    assert.equal(submits.length, 2);
    assert.ok(polls >= 1);
  });
});
