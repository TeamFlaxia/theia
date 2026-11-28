import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { EnsembleInference } from '../src/lib/adapters/crowd/ensemble-inference.ts';
import type { StreamEvent } from '../src/lib/core/types.ts';
import { createDeps } from '../src/lib/server/compose.ts';
import { createInMemoryTrainingLog, type TrainingLogPort } from '../src/lib/server/training-log.ts';

type FetchImpl = (input: string, init?: RequestInit) => Promise<Response>;

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200 });
}

function deltaFor(canvas: {
  version: number;
  spans: Array<{ start: number; end: number }>;
}): unknown {
  const span = canvas.spans[0];
  return {
    id: 'd_log',
    expert: 'code',
    baseVersion: canvas.version,
    round: 1,
    confidence: 0.9,
    ops: [{ kind: 'replace', span: [span.start, span.end], text: 'Crowd', tokenProbs: [0.9] }],
  };
}

async function collect(
  adapter: EnsembleInference,
  conversationId?: string,
): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  const request = {
    messages: [{ role: 'user' as const, content: 'hi' }],
    ...(conversationId ? { conversationId } : {}),
  };
  for await (const event of adapter.stream(request, new AbortController().signal)) {
    events.push(event);
  }
  return events;
}

function adapterWith(log?: TrainingLogPort): EnsembleInference {
  let payload: Record<string, any> = {};
  const fetchImpl: FetchImpl = async (url, init) => {
    if (url.endsWith('/crowd/tasks')) {
      payload = (JSON.parse(String(init?.body)) as Record<string, any>).payload;
      return json({ taskId: 'task_log' });
    }
    return json({
      status: 'done',
      result: { deltas: payload.round === 1 ? [deltaFor(payload.canvas)] : [] },
    });
  };
  return new EnsembleInference({
    baseUrl: 'https://crowd.example.com',
    apiKey: 'k',
    fetchImpl: fetchImpl as never,
    pollIntervalMs: 1,
    maxRounds: 2,
    experts: ['code'],
    draft: { text: 'A ____', spans: [{ id: 's1', start: 2, end: 6 }] },
    ...(log ? { trainingLog: log } : {}),
  });
}

describe('EnsembleInference training-log hook', () => {
  it('appends one entry per committed span without changing stream events', async () => {
    const logged = collect(adapterWith(createInMemoryTrainingLog()), 'conv_1');
    const plain = collect(adapterWith());
    const loggedEvents = await logged;
    const plainEvents = await plain;

    assert.deepEqual(loggedEvents, plainEvents);
    const tokens = loggedEvents
      .filter((event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token')
      .map((event) => event.token)
      .join('');
    assert.equal(tokens, 'Crowd');
    assert.equal(loggedEvents.at(-1)?.type, 'done');
  });

  it('records round stats, canvas version, winning delta and conversation id', async () => {
    const log = createInMemoryTrainingLog();
    await collect(adapterWith(log), 'conv_1');
    const entries = log.readAll();

    assert.equal(entries.length, 1);
    assert.equal(entries[0].round, 1);
    assert.equal(entries[0].canvasVersion, 0);
    assert.equal(entries[0].expert, 'code');
    assert.equal(entries[0].confidence, 0.9);
    assert.deepEqual(entries[0].tokenProbs, [0.9]);
    assert.equal(entries[0].committedText, 'Crowd');
    assert.ok(entries[0].margin > 0);
    assert.ok(entries[0].support >= 1);
    assert.ok(entries[0].received >= 1);
    assert.ok(entries[0].agreement >= 0 && entries[0].agreement <= 1);
    assert.ok(entries[0].latencyMs >= 0);
    assert.ok(Number.isFinite(entries[0].timestamp));
    assert.equal(entries[0].conversationId, 'conv_1');
  });

  it('does nothing when no log is injected (flag off)', async () => {
    const events = await collect(adapterWith());
    assert.equal(events.at(-1)?.type, 'done');
    const off = createDeps({ THEIA_INFERENCE_MODE: 'demo' });
    assert.equal(off.trainingLog, undefined);
    assert.equal(createDeps({ THEIA_TRAINING_LOG: '0' }).trainingLog, undefined);
  });

  it('wires a shared in-memory log only when THEIA_TRAINING_LOG=1', () => {
    const on = createDeps({ THEIA_INFERENCE_MODE: 'demo', THEIA_TRAINING_LOG: '1' });
    const onAgain = createDeps({ THEIA_INFERENCE_MODE: 'demo', THEIA_TRAINING_LOG: '1' });
    assert.ok(on.trainingLog);
    assert.equal(on.trainingLog, onAgain.trainingLog);
    assert.deepEqual(on.trainingLog!.readAll(), onAgain.trainingLog!.readAll());
  });
});
