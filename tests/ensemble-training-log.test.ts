import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { BLOCK_TOKENS, EnsembleInference } from '../src/lib/adapters/crowd/ensemble-inference.ts';
import type { StreamEvent } from '../src/lib/core/types.ts';
import { createDeps } from '../src/lib/server/compose.ts';
import { createInMemoryTrainingLog, type TrainingLogPort } from '../src/lib/server/training-log.ts';

type FetchImpl = (input: string, init?: RequestInit) => Promise<Response>;

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200 });
}

/** SPEC T1: 1 位置につき 32 確率。先頭 5 要素が 'Crowd' の各トークン、残りは低確率の尾（合計 1）。 */
const TOKEN_PROBS: number[] = [
  ...Array.from({ length: 5 }, () => 0.1),
  ...Array.from({ length: BLOCK_TOKENS - 5 }, () => 0.5 / (BLOCK_TOKENS - 5)),
];
/** 既定の gate (margin=0.05) を越えるだけの証拠を集めるための fan-out。 */
const EXPERTS = ['code', 'code1', 'code2', 'code3', 'code4', 'code5', 'code6', 'code7'];

function deltaFor(
  canvas: {
    version: number;
    spans: Array<{ start: number; end: number }>;
  },
  index: number,
  round: number,
): unknown {
  const span = canvas.spans[0];
  return {
    id: `d_log_${index}`,
    expert: 'code',
    baseVersion: canvas.version,
    round,
    confidence: 0.9,
    ops: [
      {
        kind: 'replace',
        span: [span.start, span.end],
        text: 'Crowd',
        tokenProbs: [...TOKEN_PROBS],
      },
    ],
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
  let submitted = 0;
  const taskIndex = new Map<string, number>();
  const fetchImpl: FetchImpl = async (url, init) => {
    if (url.endsWith('/crowd/tasks')) {
      payload = (JSON.parse(String(init?.body)) as Record<string, any>).payload;
      const index = submitted++;
      const taskId = `task_log_${index}`;
      taskIndex.set(taskId, index);
      return json({ taskId });
    }
    const taskId = decodeURIComponent(url.slice(url.lastIndexOf('/') + 1));
    const index = taskIndex.get(taskId) ?? 0;
    // shouldStop() enforces MIN_ROUNDS (>= 4), so every round needs valid
    // 32-token evidence; otherwise later rounds look like crowd_unavailable.
    // Rounds after the commit are rejected as locked, which keeps the single
    // committed-span log entry and the original stream events intact.
    return json({
      status: 'done',
      result: { deltas: [deltaFor(payload.canvas, index, payload.round)] },
    });
  };
  return new EnsembleInference({
    baseUrl: 'https://crowd.example.com',
    apiKey: 'k',
    fetchImpl: fetchImpl as never,
    pollIntervalMs: 1,
    maxRounds: 2,
    experts: EXPERTS,
    draft: {
      text: `A ${'_'.repeat(BLOCK_TOKENS)}`,
      spans: [{ id: 's1', start: 2, end: 2 + BLOCK_TOKENS }],
    },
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
    assert.equal(entries[0].tokenProbs.length, BLOCK_TOKENS);
    assert.ok(
      Math.abs(entries[0].tokenProbs.reduce((sum, probability) => sum + probability, 0) - 1) < 1e-9,
    );
    assert.deepEqual(entries[0].tokenProbs, TOKEN_PROBS);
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
