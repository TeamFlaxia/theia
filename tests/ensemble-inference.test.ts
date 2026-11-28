import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { EnsembleInference } from '../src/lib/adapters/crowd/ensemble-inference.ts';
import type { StreamEvent } from '../src/lib/core/types.ts';

type FetchImpl = (input: string, init?: RequestInit) => Promise<Response>;

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200 });
}

function delta(
  id: string,
  expert: string,
  baseVersion: number,
  round: number,
  span: [number, number],
  text: string,
): unknown {
  return {
    id,
    expert,
    baseVersion,
    round,
    ops: [{ kind: 'replace', span, text }],
    confidence: 0.9,
    tokenProbs: [0.9],
  };
}

async function collect(
  adapter: EnsembleInference,
  signal: AbortSignal = new AbortController().signal,
): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  for await (const event of adapter.stream(
    { messages: [{ role: 'user', content: 'hi' }] },
    signal,
  )) {
    events.push(event);
  }
  return events;
}

/** 毎ラウンド 1 つのデルタを返すが commit させない: ラウンド数だけを観測する fake。 */
function neverCommitFetch(): { fetchImpl: FetchImpl; submits(): number } {
  let submits = 0;
  let payload: Record<string, any> = {};
  return {
    submits: () => submits,
    fetchImpl: async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        submits += 1;
        payload = (JSON.parse(String(init?.body)) as Record<string, any>).payload;
        return json({ taskId: `task_${submits}` });
      }
      const canvas = payload.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      return json({
        status: 'done',
        result: {
          deltas: [
            delta(
              `d_${payload.round}`,
              'base',
              canvas.version,
              payload.round,
              [span.start, span.end],
              'Crowd',
            ),
          ],
        },
      });
    },
  };
}

const noCommitConfig = { minRounds: 99, patience: 99 };

describe('EnsembleInference request canvas', () => {
  it('builds the canvas from the user message when no draft is given', async () => {
    let seenCanvas: { text: string; spans: unknown[] } | undefined;
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const payload = (JSON.parse(String(init?.body)) as Record<string, any>).payload;
        seenCanvas = payload.canvas;
        return json({ taskId: 'task_draft' });
      }
      return json({ status: 'done', result: { deltas: [] } });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 1,
      experts: ['base'],
    });
    await assert.rejects(() => collect(adapter), /crowd_unavailable/);
    assert.ok(seenCanvas);
    assert.match(seenCanvas!.text, /hi ::/);
    assert.equal(seenCanvas!.spans.length, 3);
  });
});

describe('EnsembleInference', () => {
  it('fans out denoise rounds and streams committed spans', async () => {
    const bodies: Record<string, unknown>[] = [];
    let currentPayload: Record<string, any> = {};
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        bodies.push(body);
        currentPayload = body.payload as Record<string, any>;
        return json({ taskId: 'task_ok' });
      }
      const payload = currentPayload;
      const round = payload.round as number;
      const canvas = payload.canvas as {
        version: number;
        text: string;
        spans: Array<{ id: string; start: number; end: number }>;
      };
      const span = canvas.spans[0];
      if (round === 1) {
        return json({
          status: 'done',
          result: {
            deltas: [delta('d1', 'code', canvas.version, 1, [span.start, span.end], 'Crowd')],
          },
        });
      }
      return json({ status: 'done', result: { deltas: [] } });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 3,
      experts: ['code'],
      draft: { text: 'A ____', spans: [{ id: 's1', start: 2, end: 6 }] },
    });
    const events = await collect(adapter);
    const tokens = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.equal(tokens, 'Crowd');
    assert.equal(events.at(-1)?.type, 'done');
    assert.ok(bodies.length >= 1);
    assert.equal(bodies[0].workload, 'theia-inference');
    const firstPayload = bodies[0].payload as Record<string, unknown>;
    assert.equal(firstPayload.phase, 'denoise');
    assert.equal(firstPayload.round, 1);
    assert.equal(firstPayload.expert, undefined);
    assert.ok(firstPayload.canvas);
  });

  it('rejects stale baseVersion and spoofed experts', async () => {
    let currentPayload: Record<string, any> = {};
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        currentPayload = (JSON.parse(String(init?.body)) as Record<string, any>).payload;
        return json({ taskId: 'task_spoof' });
      }
      const payload = currentPayload;
      const span = payload.canvas.spans[0];
      const stale = payload.round === 1;
      return json({
        status: 'done',
        result: {
          deltas: [
            stale
              ? delta('d1', 'evil', -1, 1, [span.start, span.end], 'BAD')
              : delta(
                  'd2',
                  'code',
                  payload.canvas.version,
                  payload.round,
                  [span.start, span.end],
                  'OK',
                ),
          ],
        },
      });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 2,
      experts: ['code'],
      draft: { text: 'A ____', spans: [{ id: 's1', start: 2, end: 6 }] },
    });
    const events = await collect(adapter);
    const tokens = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.ok(!tokens.includes('BAD'));
    assert.equal(tokens, 'OK');
  });

  it("sends the task expert and drops deltas claiming another task's expert", async () => {
    const payloads: Record<string, Record<string, unknown>> = {};
    let currentPayload: Record<string, any> = {};
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const body = JSON.parse(String(init?.body)) as Record<string, any>;
        currentPayload = body.payload;
        const taskId = `task_${String(currentPayload.expert)}`;
        payloads[taskId] = currentPayload;
        return json({ taskId });
      }
      const taskId = decodeURIComponent(url.split('/').at(-1) ?? '');
      const canvas = currentPayload.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      if (taskId === 'task_code' && currentPayload.round === 1) {
        return json({
          status: 'done',
          result: {
            deltas: [
              // task_code が task_math の expert 名を名乗るデルタは捨てられるべき。
              delta('spoof', 'math', canvas.version, 1, [span.start, span.end], 'BAD'),
              delta('good', 'code', canvas.version, 1, [span.start, span.end], 'OK'),
            ],
          },
        });
      }
      return json({ status: 'done', result: { deltas: [] } });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 2,
      experts: ['code', 'math'],
      sendExpert: true,
      draft: { text: 'A ____', spans: [{ id: 's1', start: 2, end: 6 }] },
    });
    const events = await collect(adapter);
    assert.equal(payloads.task_code?.expert, 'code');
    assert.equal(payloads.task_math?.expert, 'math');
    const tokens = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.ok(!tokens.includes('BAD'));
    assert.equal(tokens, 'OK');
  });

  it('stops immediately on abort', async () => {
    const controller = new AbortController();
    const fetchImpl: FetchImpl = async (url) => {
      controller.abort();
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_abort' });
      return json({ status: 'processing' });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      experts: ['code'],
      draft: { text: 'A ____', spans: [{ id: 's1', start: 2, end: 6 }] },
    });
    assert.deepEqual(await collect(adapter, controller.signal), []);
  });
});

describe('EnsembleInference response limits', () => {
  const huge = 'x'.repeat(512_001);

  function oversizedBody(onPull: () => void): ReadableStream<Uint8Array> {
    return new ReadableStream<Uint8Array>({
      pull(controller) {
        onPull();
        controller.enqueue(new TextEncoder().encode(huge));
      },
    });
  }

  /** 上限 Enforcement が壊れた場合にテスト全体がハングしないための番人。 */
  async function bounded(adapter: EnsembleInference): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const guard = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error('response_was_read_unbounded')), 500);
    });
    try {
      await Promise.race([collect(adapter), guard]);
    } finally {
      clearTimeout(timer);
    }
  }

  it('rejects an oversized submit response without draining it', async () => {
    let reads = 0;
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) {
        return new Response(
          oversizedBody(() => {
            reads += 1;
          }),
          { status: 200 },
        );
      }
      return json({ status: 'done', result: { deltas: [] } });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 1,
      experts: ['base'],
    });
    // submit が全失敗するため stream は crowd_unavailable にするが、
    // ボディは最初のチャンクで読み取りを打ち切る（無限に pull しない）。
    await assert.rejects(() => bounded(adapter), /crowd_unavailable/);
    assert.ok(reads <= 2, 'must stop reading once the byte limit is exceeded');
  });

  it('does not buffer an oversized poll response', async () => {
    let reads = 0;
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_huge' });
      reads += 1;
      return new Response(
        oversizedBody(() => {}),
        { status: 200 },
      );
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 1,
      experts: ['base'],
    });
    await assert.rejects(() => bounded(adapter), /crowd_unavailable/);
    assert.ok(reads <= 2, 'must not drain the whole poll body');
  });
});

describe('EnsembleInference budgets', () => {
  it('stops after the default 3 rounds when maxRounds is omitted', async () => {
    const fake = neverCommitFetch();
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fake.fetchImpl as never,
      pollIntervalMs: 1,
      experts: ['base'],
      config: noCommitConfig,
    });
    const events = await collect(adapter);
    assert.equal(fake.submits(), 3);
    assert.equal(events.at(-1)?.type, 'done');
  });

  it('honors an explicit maxRounds of 8', async () => {
    const fake = neverCommitFetch();
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fake.fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 8,
      experts: ['base'],
      config: noCommitConfig,
    });
    const events = await collect(adapter);
    assert.equal(fake.submits(), 8);
    assert.equal(events.at(-1)?.type, 'done');
  });

  it('fails when a round produces no first event before its budget', async () => {
    const fetchImpl: FetchImpl = async (url) => {
      if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_never' });
      return json({ status: 'processing' });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      firstEventTimeoutMs: 20,
      timeoutMs: 2_000,
      maxRounds: 1,
      experts: ['base'],
    });
    const startedAt = performance.now();
    await assert.rejects(() => collect(adapter), /crowd_unavailable/);
    // 予算を過ぎたら end-to-end timeout (2s) を待たずに fail すること。
    assert.ok(performance.now() - startedAt < 500);
  });

  it('accepts a first event that arrives inside the budget', async () => {
    let payload: Record<string, any> = {};
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        payload = (JSON.parse(String(init?.body)) as Record<string, any>).payload;
        return json({ taskId: 'task_in_time' });
      }
      await new Promise((resolve) => setTimeout(resolve, 15));
      const canvas = payload.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      return json({
        status: 'done',
        result: {
          deltas: [
            delta(
              'd_in_time',
              'base',
              canvas.version,
              payload.round,
              [span.start, span.end],
              'Crowd',
            ),
          ],
        },
      });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      firstEventTimeoutMs: 500,
      timeoutMs: 2_000,
      maxRounds: 1,
      experts: ['base'],
    });
    const events = await collect(adapter);
    const tokens = events
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.equal(tokens, 'Crowd');
    assert.equal(events.at(-1)?.type, 'done');
  });

  it('enforces one request-wide deadline across rounds without an empty success', async () => {
    const fake = neverCommitFetch();
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fake.fetchImpl as never,
      pollIntervalMs: 1,
      timeoutMs: 50,
      firstEventTimeoutMs: 5_000,
      experts: ['base'],
      config: noCommitConfig,
    });
    const events: StreamEvent[] = [];
    await assert.rejects(async () => {
      for await (const event of adapter.stream(
        { messages: [{ role: 'user', content: 'hi' }] },
        new AbortController().signal,
      )) {
        events.push(event);
        // ラウンド 1 の meta を読んだ時点で共通 deadline を過ぎさせる。
        if (event.type === 'meta') await new Promise((resolve) => setTimeout(resolve, 70));
      }
    }, /crowd_unavailable/);
    assert.equal(fake.submits(), 1);
    assert.equal(
      events.some((event) => event.type === 'done'),
      false,
    );
  });
});
