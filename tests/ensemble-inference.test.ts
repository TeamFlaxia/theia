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
