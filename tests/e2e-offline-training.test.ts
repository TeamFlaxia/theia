import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { StreamEvent } from '../src/lib/core/types.ts';
import { createDeps, type TheiaDeps, type TheiaEnv } from '../src/lib/server/compose.ts';
import { handleApi } from '../src/lib/server/handler.ts';

const EXPECTED_TEXT = 'Crowd'.padEnd(32, '_');
const TOKEN_PROBS = Array.from({ length: 32 }, () => 0.9);
const EXPERTS = ['code', 'math'];
const CONVERSATION_ID = 'conv_e2e_offline';
const CROWD_URL = 'https://crowd.example.com';
/** 1 コミット（span の確定）につき 1 エントリ。expert ごとではない（二重計上しない）。 */
const EXPECTED_ENTRIES_PER_REQUEST = 1;

interface SubmitPayload {
  expert: string;
  round: number;
  canvas: {
    version: number;
    text: string;
    spans: Array<{ id: string; start: number; end: number }>;
  };
}

interface FakeCrowd {
  readonly submits: number;
  restore(): void;
}

/** submit -> poll を模した Crowd。delta の expert は投げた payload.expert に合わせる。 */
function installCrowd(): FakeCrowd {
  const originalFetch = globalThis.fetch;
  const tasks = new Map<string, SubmitPayload>();
  let submits = 0;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith('/crowd/tasks')) {
      const body = JSON.parse(String(init?.body)) as { payload: SubmitPayload };
      const payload = body.payload;
      const taskId = `task_${submits}_${payload.expert}`;
      submits += 1;
      tasks.set(taskId, payload);
      return new Response(JSON.stringify({ taskId }), { status: 200 });
    }
    const taskId = decodeURIComponent(url.slice(url.lastIndexOf('/') + 1));
    const payload = tasks.get(taskId);
    assert.ok(payload, `unexpected poll for ${taskId}`);
    // 2 expert 分の delta を、各 task から 1 つずつ返す（expert 名は payload.expert に束縛）。
    const span = payload.canvas.spans[0];
    const deltas =
      payload.round === 1
        ? [
            {
              id: `d_${payload.expert}_1`,
              expert: payload.expert,
              baseVersion: payload.canvas.version,
              round: payload.round,
              confidence: 0.9,
              ops: [
                {
                  kind: 'replace',
                  span: [span.start, span.end],
                  text: EXPECTED_TEXT,
                  tokenProbs: TOKEN_PROBS,
                },
              ],
            },
          ]
        : [];
    return new Response(JSON.stringify({ status: 'done', result: { deltas } }), { status: 200 });
  }) as typeof fetch;
  return {
    get submits() {
      return submits;
    },
    restore() {
      globalThis.fetch = originalFetch;
    },
  };
}

function ensembleEnv(trainingLog?: string): TheiaEnv {
  return {
    THEIA_INFERENCE_MODE: 'crowd',
    CROWD_ORCHESTRATOR_URL: CROWD_URL,
    CROWD_API_KEY: 'k',
    THEIA_CROWD_POLL_MS: '1',
    THEIA_CROWD_MAX_POLL_MS: '2',
    THEIA_ENSEMBLE: '1',
    THEIA_ENSEMBLE_SEND_EXPERT: '1',
    THEIA_ENSEMBLE_EXPERTS: EXPERTS.join(','),
    THEIA_ENSEMBLE_MAX_ROUNDS: '1',
    ...(trainingLog === undefined ? {} : { THEIA_TRAINING_LOG: trainingLog }),
  };
}

function chat(): Request {
  return new Request('http://localhost/api/chat', {
    method: 'POST',
    headers: { 'content-type': 'application/json', origin: 'https://app.example.com' },
    body: JSON.stringify({
      messages: [{ role: 'user', content: 'hello' }],
      conversationId: CONVERSATION_ID,
    }),
  });
}

/** ': connected' / ': ping' のコメントは data 行だけを見て除外する。 */
function parseSse(body: string): StreamEvent[] {
  return body
    .split('\n\n')
    .map((chunk) => chunk.trim())
    .filter(Boolean)
    .map((chunk) => chunk.split('\n').find((line) => line.startsWith('data:')))
    .filter((line): line is string => Boolean(line))
    .map((line) => JSON.parse(line.slice('data:'.length).trim()) as StreamEvent);
}

async function runChat(deps: TheiaDeps): Promise<{ body: string; events: StreamEvent[] }> {
  const response = await handleApi(chat(), deps);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get('content-type'), 'text/event-stream; charset=utf-8');
  const body = await response.text();
  return { body, events: parseSse(body) };
}

function assertCommittedStream(body: string, events: StreamEvent[], submits: number): void {
  assert.ok(body.startsWith(': connected\n\n'));
  assert.equal(events[0]?.type, 'meta');
  assert.equal(events.at(-1)?.type, 'done');

  const meta = events.find(
    (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
  );
  assert.ok(meta);
  assert.equal(meta.meta.engine, 'crowd');
  assert.equal(meta.meta.paths, 2);
  assert.deepEqual(
    meta.meta.nodes.map((node) => node.id),
    EXPERTS,
  );
  assert.ok(meta.meta.merge.steps.length >= 1);
  assert.ok(meta.meta.merge.steps[0].committed >= 1);

  const tokens = events.filter(
    (event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token',
  );
  assert.equal(tokens.map((event) => event.token).join(''), EXPECTED_TEXT);

  const done = events.at(-1);
  if (done?.type === 'done') {
    assert.deepEqual(done.usage, { steps: EXPERTS.length, tokens: EXPECTED_TEXT.length });
  }
  assert.equal(submits, EXPERTS.length);
}

describe('E2E: createDeps -> handleApi -> EnsembleInference -> SSE -> commit log', () => {
  it('commits a span without changing the stream and records the decision', async () => {
    const crowd = installCrowd();
    try {
      const deps = createDeps(ensembleEnv('1'));
      assert.ok(deps.trainingLog);
      const before = deps.trainingLog.readAll().length;
      const { body, events } = await runChat(deps);

      assertCommittedStream(body, events, crowd.submits);
      assert.deepEqual(
        deps.trainingLog
          .readAll()
          .slice(before)
          .map((entry) => entry.committedText),
        Array(EXPECTED_ENTRIES_PER_REQUEST).fill(EXPECTED_TEXT),
      );
      const health = await handleApi(new Request('http://localhost/api/health'), deps);
      const healthBody = (await health.json()) as Record<string, unknown>;
      assert.equal(healthBody.inference, 'crowd');
      assert.equal(healthBody.degraded, false);
    } finally {
      crowd.restore();
    }
  });

  it('logs expert, committedText, margin and other round stats', async () => {
    const crowd = installCrowd();
    try {
      const deps = createDeps(ensembleEnv('1'));
      const log = deps.trainingLog!;
      const before = log.readAll().length;
      await runChat(deps);
      const added = log.readAll().slice(before);
      assert.equal(added.length, EXPECTED_ENTRIES_PER_REQUEST);

      const entry = added[0];
      assert.ok(EXPERTS.includes(entry.expert));
      assert.equal(entry.committedText, EXPECTED_TEXT);
      assert.equal(entry.round, 1);
      assert.equal(entry.canvasVersion, 0);
      assert.deepEqual(entry.tokenProbs, TOKEN_PROBS);
      assert.ok(entry.confidence > 0);
      assert.ok(entry.margin > 0);
      assert.ok(entry.support >= 1);
      assert.equal(entry.received, 2);
      assert.ok(entry.agreement >= 0 && entry.agreement <= 1);
      assert.ok(entry.latencyMs >= 0);
      assert.ok(Number.isFinite(entry.timestamp));
      assert.equal(entry.conversationId, CONVERSATION_ID);
    } finally {
      crowd.restore();
    }
  });

  it('sends the same request twice: identical SSE and the same log count per request', async () => {
    const crowd = installCrowd();
    try {
      const deps = createDeps(ensembleEnv('1'));
      const log = deps.trainingLog!;
      const before = log.readAll().length;

      const first = await runChat(deps);
      const afterFirst = log.readAll().length;
      const second = await runChat(deps);
      const afterSecond = log.readAll().length;

      assert.equal(first.body, second.body);
      assert.deepEqual(first.events, second.events);
      assert.equal(afterFirst - before, EXPECTED_ENTRIES_PER_REQUEST);
      assert.equal(afterSecond - afterFirst, EXPECTED_ENTRIES_PER_REQUEST);
      assert.equal(afterSecond - before, 2 * EXPECTED_ENTRIES_PER_REQUEST);
      assert.equal(crowd.submits, 2 * EXPERTS.length);
    } finally {
      crowd.restore();
    }
  });

  it('leaves the log untouched and streams the same SSE without THEIA_TRAINING_LOG', async () => {
    const crowd = installCrowd();
    try {
      const on = createDeps(ensembleEnv('1'));
      const off = createDeps(ensembleEnv());
      assert.ok(on.trainingLog);
      assert.equal(off.trainingLog, undefined);

      const before = on.trainingLog.readAll().length;
      const onStream = await runChat(on);
      const afterOn = on.trainingLog.readAll().length;
      const offStream = await runChat(off);
      const afterOff = on.trainingLog.readAll().length;

      assert.equal(afterOn - before, EXPECTED_ENTRIES_PER_REQUEST);
      assert.equal(afterOff, afterOn);
      assert.equal(onStream.body, offStream.body);
      assert.deepEqual(onStream.events, offStream.events);
    } finally {
      crowd.restore();
    }
  });
});
