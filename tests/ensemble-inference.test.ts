import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  BLOCK_TOKENS,
  DEFAULT_EXPERTS,
  DEFAULT_MAX_ROUNDS,
  draftFromRequest,
  EnsembleInference,
  MIN_ROUNDS,
  TOP_K,
} from '../src/lib/adapters/crowd/ensemble-inference.ts';
import type { StreamEvent } from '../src/lib/core/types.ts';

type FetchImpl = (input: string, init?: RequestInit) => Promise<Response>;
type Payload = Record<string, any>;

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200 });
}

const PROBS = Array.from({ length: BLOCK_TOKENS }, () => 0.9);
/** 32 トークンのブロックを表す確定済みテキスト。 */
const CROWD = 'Crowd'.padEnd(BLOCK_TOKENS, '_');
const OTHER = 'Other'.padEnd(BLOCK_TOKENS, '_');

function delta(
  id: string,
  expert: string,
  baseVersion: number,
  round: number,
  span: [number, number],
  text: string,
  tokenProbs: number[] = PROBS,
): unknown {
  return {
    id,
    expert,
    baseVersion,
    round,
    ops: [{ kind: 'replace', span, text, tokenProbs }],
    confidence: 0.9,
  };
}

async function collect(
  adapter: EnsembleInference,
  request = { messages: [{ role: 'user' as const, content: 'hi' }] },
  signal: AbortSignal = new AbortController().signal,
): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  for await (const event of adapter.stream(request, signal)) {
    events.push(event);
  }
  return events;
}

/**
 * store.svelte.ts と同じ取り扱い: snapshot 付き token は追記せず全文を置換する。
 * 改訂ラウンドの古いテキストが残らないことを全テストで検証できるようにする。
 */
function tokensOf(events: readonly StreamEvent[]): string {
  let text = '';
  for (const event of events) {
    if (event.type !== 'token') continue;
    text = event.snapshot ?? text + event.token;
  }
  return text;
}

/** 毎ラウンド 1 つのデルタを返すが commit させない: ラウンド数だけを観測する fake。 */
function neverCommitFetch(): { fetchImpl: FetchImpl; submits(): number } {
  let submits = 0;
  let payload: Payload = {};
  return {
    submits: () => submits,
    fetchImpl: async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        submits += 1;
        payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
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

describe('EnsembleInference request canvas', () => {
  it('builds one 32-token open span from the user message', () => {
    const draft = draftFromRequest({ messages: [{ role: 'user', content: ' hi  there ' }] });
    assert.equal(draft.spans.length, 1);
    assert.equal(draft.spans[0].id, 's1');
    assert.equal(draft.spans[0].end - draft.spans[0].start, BLOCK_TOKENS);
    assert.equal(draft.spans[0].start, draft.text.indexOf('_'.repeat(BLOCK_TOKENS)));
    assert.match(draft.text, /^hi there :: /);
    assert.equal(draft.text.length, 'hi there :: '.length + BLOCK_TOKENS);
  });

  it('stamps version/round and keeps the canvas within wire bounds', async () => {
    const seen: Payload[] = [];
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        seen.push((JSON.parse(String(init?.body)) as { payload: Payload }).payload);
        return json({ taskId: 'task_draft' });
      }
      const canvas = seen.at(-1)!.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      return json({
        status: 'done',
        result: {
          deltas: [delta('d_draft', 'base', canvas.version, 1, [span.start, span.end], CROWD)],
        },
      });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      maxRounds: 1,
      experts: ['base'],
    });
    const events = await collect(adapter);
    assert.equal(events.at(-1)?.type, 'done');
    assert.equal(seen.length, 1);
    assert.equal(seen[0].round, 1);
    assert.equal(seen[0].canvas.version, 0);
    assert.equal(seen[0].canvas.spans.length, 1);
    assert.ok(seen[0].canvas.text.length <= 16_000);
    assert.throws(
      () =>
        new EnsembleInference({
          baseUrl: 'https://crowd.example.com',
          apiKey: 'k',
          fetchImpl: fetchImpl as never,
          draft: { text: 'x'.repeat(16_001), spans: [] },
        }),
      /draft_canvas_too_large/,
    );
  });
});

describe('EnsembleInference 8-way fan-out', () => {
  it('fans 8 denoise tasks out against one snapshot and merges per-position votes', async () => {
    const payloads: Payload[] = [];
    const tasks = new Map<string, Payload>();
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
        payloads.push(payload);
        const taskId = `task_${payload.expert}`;
        tasks.set(taskId, payload);
        return json({ taskId });
      }
      const taskId = decodeURIComponent(url.split('/').at(-1) ?? '');
      const payload = tasks.get(taskId)!;
      const canvas = payload.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      // 5 experts が CROWD、3 experts が OTHER を選ぶ。確率は同じなので
      // 重み付き平均 + count penalty で CROWD が勝つ。
      const text = ['e0', 'e1', 'e2', 'e3', 'e4'].includes(payload.expert) ? CROWD : OTHER;
      return json({
        status: 'done',
        result: {
          deltas: [
            delta(
              `d_${payload.expert}_1`,
              payload.expert,
              canvas.version,
              1,
              [span.start, span.end],
              text,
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
      sendExpert: true,
      experts: [...DEFAULT_EXPERTS],
    });
    const events = await collect(adapter);
    assert.deepEqual(
      payloads.slice(0, 8).map((payload) => payload.expert),
      [...DEFAULT_EXPERTS],
    );
    // 8 合一意でも最低 MIN_ROUNDS ラウンドは回す。
    assert.equal(payloads.length, 8 * MIN_ROUNDS);
    for (let index = 0; index < payloads.length; index += 1) {
      const payload = payloads[index];
      assert.equal(payload.phase, 'denoise');
      assert.equal(payload.steps, 1);
      assert.equal(payload.topK, TOP_K);
      assert.equal(payload.round, Math.floor(index / 8) + 1);
    }
    // 2 ラウンド目以降はコミット済み canvas を version/round 付きで受け取る。
    assert.equal(payloads[0].canvas.version, 0);
    assert.equal(payloads[8].canvas.version, 1);
    assert.ok(String(payloads[8].canvas.text).includes(CROWD));
    for (const payload of payloads.slice(0, 8)) {
      assert.deepEqual(payload.canvas, payloads[0].canvas);
    }
    assert.equal(tokensOf(events), CROWD);
    const metas = events.filter(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.deepEqual(metas[0].meta.stats, {
      received: 8,
      applied: 8,
      committed: 1,
      agreement: 1,
      usedRounds: 1,
    });
    assert.equal(metas.at(-1)?.meta.stats?.usedRounds, MIN_ROUNDS);
    assert.deepEqual(events.at(-1), {
      type: 'done',
      usage: { steps: 8 * MIN_ROUNDS, tokens: BLOCK_TOKENS },
    });
  });

  it('falls back to the best candidate after the minimum rounds instead of an empty answer', async () => {
    const payloads: Payload[] = [];
    const tasks = new Map<string, Payload>();
    const commas = ','.repeat(BLOCK_TOKENS);
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
        payloads.push(payload);
        const taskId = `task_${payload.expert}`;
        tasks.set(taskId, payload);
        return json({ taskId });
      }
      const taskId = decodeURIComponent(url.split('/').at(-1) ?? '');
      const payload = tasks.get(taskId)!;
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
              `d_${payload.expert}_${payload.round}`,
              payload.expert,
              canvas.version,
              payload.round,
              [span.start, span.end],
              commas,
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
      sendExpert: true,
      experts: ['e0'],
    });
    const events = await collect(adapter);
    // 最低ラウンドまではポン引きを拒否し、その後 1 度だけ fallback で確定する。
    const metas = events.filter(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    for (const meta of metas.slice(0, MIN_ROUNDS - 1)) {
      assert.equal(meta.meta.stats?.committed, 0);
      assert.equal(meta.meta.stats?.commitReason, undefined);
    }
    const fallbackMeta = metas.find((meta) => meta.meta.stats?.commitReason === 'fallback-best');
    assert.ok(fallbackMeta, 'the fallback must be visible in meta.stats');
    assert.equal(fallbackMeta.meta.stats?.usedRounds, MIN_ROUNDS);
    assert.equal(fallbackMeta.meta.stats?.committed, 1);
    assert.equal(tokensOf(events), commas);
    // 退化したコミットは complete とみなされず、patience で停止する。
    assert.equal(payloads.length, MIN_ROUNDS + 3);
    assert.equal(metas.at(-1)?.meta.stats?.committed, 0);
  });

  it('keeps the span open and revisable across multiple rounds', async () => {
    const rounds = 6;
    const texts = Array.from({ length: rounds }, (_unused, index) =>
      `WORD${index + 1}`.padEnd(BLOCK_TOKENS, '_'),
    );
    const payloads: Payload[] = [];
    const tasks = new Map<string, Payload>();
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
        payloads.push(payload);
        const taskId = `task_${payload.expert}_${payload.round}`;
        tasks.set(taskId, payload);
        return json({ taskId });
      }
      const taskId = decodeURIComponent(url.split('/').at(-1) ?? '');
      const payload = tasks.get(taskId)!;
      const canvas = payload.canvas as {
        version: number;
        spans: Array<{ start: number; end: number; open: boolean }>;
      };
      const span = canvas.spans[0];
      return json({
        status: 'done',
        result: {
          deltas: [
            delta(
              `d_${payload.expert}_${payload.round}`,
              payload.expert,
              canvas.version,
              payload.round,
              [span.start, span.end],
              texts[payload.round - 1],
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
      sendExpert: true,
      experts: [...DEFAULT_EXPERTS],
      maxRounds: rounds,
    });
    const events = await collect(adapter);
    assert.equal(payloads.length, rounds * DEFAULT_EXPERTS.length);
    for (let round = 1; round <= rounds; round += 1) {
      const payloadsForRound = payloads.slice((round - 1) * 8, round * 8);
      const canvas = payloadsForRound[0].canvas as {
        version: number;
        text: string;
        spans: Array<{ start: number; end: number; open: boolean }>;
      };
      // コミット済みでも span は open のまま。round 2..N も編集可能。
      assert.equal(canvas.spans[0].open, true, `round ${round} span must stay open`);
      assert.equal(canvas.version, round - 1);
      for (const payload of payloadsForRound) {
        assert.equal(payload.round, round);
        assert.deepEqual(payload.canvas, canvas);
      }
    }
    // 全ラウンドで delta が届き、毎ラウンド version / round が進む。
    const metas = events.filter(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.equal(metas.at(-1)?.meta.stats?.usedRounds, rounds);
    // delta は replace なので、改訂が重なっても表示されるのは最後の committed text だけ。
    assert.equal(tokensOf(events), texts.at(-1));
    const tokenEvents = events.filter(
      (event): event is Extract<StreamEvent, { type: 'token' }> => event.type === 'token',
    );
    assert.ok(tokenEvents.length > 0);
    // 各チャンクは「その時点の全文」を snapshot として運び、履歴を連結しない。
    for (const event of tokenEvents) {
      assert.ok(event.snapshot !== undefined, 'token must carry a replace snapshot');
      assert.ok(
        texts.some((text) => text.startsWith(event.snapshot!)),
        'snapshot must be a prefix of the committed text, not a concatenation of rounds',
      );
    }
    assert.equal(tokenEvents.at(-1)?.snapshot, texts.at(-1));
    assert.equal(events.at(-1)?.type, 'done');
  });

  /** 指定 expert の poll だけを壊す fake（'bad-body' は不正 JSON、'hang' は abort まで保留）。 */
  function failingPollFetch(
    failing: readonly string[],
    mode: 'bad-body' | 'hang',
  ): { fetchImpl: FetchImpl; payloads: Payload[] } {
    const payloads: Payload[] = [];
    const tasks = new Map<string, Payload>();
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
        payloads.push(payload);
        const taskId = `task_${payload.expert}_${payload.round}`;
        tasks.set(taskId, payload);
        return json({ taskId });
      }
      const taskId = decodeURIComponent(url.split('/').at(-1) ?? '');
      const payload = tasks.get(taskId)!;
      if (failing.includes(String(payload.expert))) {
        if (mode === 'bad-body') return new Response('not-json', { status: 200 });
        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener(
            'abort',
            () => reject(new DOMException('aborted', 'AbortError')),
            { once: true },
          );
        });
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
              `d_${taskId}`,
              payload.expert,
              canvas.version,
              payload.round,
              [span.start, span.end],
              CROWD,
            ),
          ],
        },
      });
    };
    return { fetchImpl, payloads };
  }

  it('keeps the stream alive when 7 of 8 experts fail to poll and reports the failures', async () => {
    const fake = failingPollFetch(['e7'], 'bad-body');
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fake.fetchImpl as never,
      pollIntervalMs: 1,
      sendExpert: true,
      experts: [...DEFAULT_EXPERTS],
      maxRounds: 1,
    });
    const events = await collect(adapter);
    assert.equal(events.at(-1)?.type, 'done');
    assert.equal(tokensOf(events), CROWD);
    const meta = events.find(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.equal(meta?.meta.stats?.pollFailures, 1);
    assert.equal(meta?.meta.stats?.received, 7);
    assert.equal(fake.payloads.length, 8);
    // steps は実際に dispatch した forward 数。poll が壊れても forward 自体は行われている。
    assert.deepEqual(events.at(-1), {
      type: 'done',
      usage: { steps: 8, tokens: BLOCK_TOKENS },
    });
  });

  it('tolerates a hanging expert without waiting past the round budget', async () => {
    const fake = failingPollFetch(['e7'], 'hang');
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fake.fetchImpl as never,
      pollIntervalMs: 1,
      firstEventTimeoutMs: 30,
      sendExpert: true,
      experts: [...DEFAULT_EXPERTS],
      maxRounds: 1,
    });
    const startedAt = performance.now();
    const events = await collect(adapter);
    assert.ok(performance.now() - startedAt < 500, 'one hang must not stall the request');
    assert.equal(events.at(-1)?.type, 'done');
    assert.equal(tokensOf(events), CROWD);
    const meta = events.find(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.equal(meta?.meta.stats?.pollFailures, 1);
  });

  it('throws crowd_unavailable when every expert poll fails', async () => {
    const fake = failingPollFetch([...DEFAULT_EXPERTS], 'bad-body');
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fake.fetchImpl as never,
      pollIntervalMs: 1,
      sendExpert: true,
      experts: [...DEFAULT_EXPERTS],
      maxRounds: 1,
    });
    await assert.rejects(() => collect(adapter), /crowd_unavailable/);
  });

  it('retries empty rounds and finishes with done instead of crowd_unavailable', async () => {
    const payloads: Payload[] = [];
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        payloads.push((JSON.parse(String(init?.body)) as { payload: Payload }).payload);
        return json({ taskId: `task_${payloads.length}` });
      }
      // 最初の 2 ラウンドは delta なし。以降は有効な提案を返す。
      const round = payloads.at(-1)!.round;
      if (round <= 2) return json({ status: 'done', result: { deltas: [] } });
      const canvas = payloads.at(-1)!.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      return json({
        status: 'done',
        result: {
          deltas: [
            delta(`d_${round}`, 'base', canvas.version, round, [span.start, span.end], CROWD),
          ],
        },
      });
    };
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fetchImpl as never,
      pollIntervalMs: 1,
      experts: ['base'],
      maxRounds: MIN_ROUNDS,
    });
    const events = await collect(adapter);
    assert.equal(events.at(-1)?.type, 'done');
    assert.equal(tokensOf(events), CROWD);
    const metas = events.filter(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.equal(metas.at(-1)?.meta.stats?.usedRounds, MIN_ROUNDS);
    assert.equal(payloads.length, MIN_ROUNDS);
  });

  it('is deterministic regardless of task completion order', async () => {
    const payloads: Payload[] = [];
    const tasks = new Map<string, Payload>();
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        const payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
        payloads.push(payload);
        const taskId = `task_${payload.expert}`;
        tasks.set(taskId, payload);
        return json({ taskId });
      }
      const taskId = decodeURIComponent(url.split('/').at(-1) ?? '');
      const payload = tasks.get(taskId)!;
      const canvas = payload.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      // 到着順を逆にしても同じマージ結果になるように意図的に遅らせる。
      const index = DEFAULT_EXPERTS.indexOf(payload.expert);
      if (index < 4) await new Promise((resolve) => setTimeout(resolve, 2));
      return json({
        status: 'done',
        result: {
          deltas: [
            delta(
              `d_${payload.expert}`,
              payload.expert,
              canvas.version,
              1,
              [span.start, span.end],
              index === 4 ? OTHER : CROWD,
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
      sendExpert: true,
      experts: [...DEFAULT_EXPERTS],
    });
    assert.equal(tokensOf(await collect(adapter)), CROWD);
  });

  it('requires 32 tokenProbs on every delta (SPEC T1)', async () => {
    // @flaxia/node 0.11.7 が 32 個の tokenProbs を付与する（SPEC T1）。
    // null は tokenProbs 自体が欠けているケース。
    const cases: Array<number[] | null> = [
      null,
      PROBS.slice(0, 1),
      PROBS.slice(0, 31),
      [...PROBS, 0.9],
    ];
    for (const tokenProbs of cases) {
      let payload: Payload = {};
      const fetchImpl: FetchImpl = async (url, init) => {
        if (url.endsWith('/crowd/tasks')) {
          payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
          return json({ taskId: 'task_bad_probs' });
        }
        const canvas = payload.canvas as {
          version: number;
          spans: Array<{ start: number; end: number }>;
        };
        const span = canvas.spans[0];
        const raw = delta(
          'd_bad',
          'e0',
          canvas.version,
          1,
          [span.start, span.end],
          CROWD,
          tokenProbs ?? PROBS,
        ) as { ops: Array<Record<string, unknown>> };
        if (tokenProbs === null) delete raw.ops[0].tokenProbs;
        return json({ status: 'done', result: { deltas: [raw] } });
      };
      const adapter = new EnsembleInference({
        baseUrl: 'https://crowd.example.com',
        apiKey: 'k',
        fetchImpl: fetchImpl as never,
        pollIntervalMs: 1,
        experts: ['e0'],
        maxRounds: MIN_ROUNDS,
      });
      // 不正な delta は受理されないが、error ではなく graceful に done になる。
      const events = await collect(adapter);
      assert.equal(events.at(-1)?.type, 'done');
      assert.equal(tokensOf(events), '');
      const firstMeta = events.find(
        (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
      );
      assert.ok(firstMeta?.meta.stats);
      assert.equal(firstMeta.meta.stats.committed, 0);
    }
  });

  it('rejects stale baseVersion and spoofed experts', async () => {
    let payload: Payload = {};
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
        return json({ taskId: 'task_spoof' });
      }
      const canvas = payload.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      if (payload.round === 1) {
        return json({
          status: 'done',
          result: {
            deltas: [
              delta('d_stale', 'evil', -1, 1, [span.start, span.end], CROWD),
              delta('d_wrong_round', 'e0', canvas.version, 9, [span.start, span.end], CROWD),
            ],
          },
        });
      }
      return json({
        status: 'done',
        result: {
          deltas: [
            delta('d_ok', 'e0', canvas.version, payload.round, [span.start, span.end], CROWD),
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
      experts: ['e0'],
      sendExpert: true,
      draft: { text: `A ${'_'.repeat(BLOCK_TOKENS)}`, spans: [{ id: 's1', start: 2, end: 34 }] },
    });
    const events = await collect(adapter);
    assert.equal(tokensOf(events), CROWD);
    const meta = events.find(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.ok(meta?.meta.stats);
    // なりすましは task 束縛で捨てられ、wrong-round は stale として捨てられる。
    assert.equal(meta?.meta.stats?.received, 1);
    assert.equal(meta?.meta.stats?.committed, 0);
  });

  it("sends the task expert and drops deltas claiming another task's expert", async () => {
    const payloads: Record<string, Payload> = {};
    let current: Payload = {};
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        current = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
        const taskId = `task_${current.expert}`;
        payloads[taskId] = current;
        return json({ taskId });
      }
      const taskId = decodeURIComponent(url.split('/').at(-1) ?? '');
      const canvas = current.canvas as {
        version: number;
        spans: Array<{ start: number; end: number }>;
      };
      const span = canvas.spans[0];
      if (taskId === 'task_e0' && current.round === 1) {
        return json({
          status: 'done',
          result: {
            deltas: [
              delta('spoof', 'e1', canvas.version, 1, [span.start, span.end], CROWD),
              delta('good', 'e0', canvas.version, 1, [span.start, span.end], CROWD),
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
      maxRounds: 1,
      experts: ['e0', 'e1'],
      sendExpert: true,
      draft: { text: `A ${'_'.repeat(BLOCK_TOKENS)}`, spans: [{ id: 's1', start: 2, end: 34 }] },
    });
    const events = await collect(adapter);
    assert.equal(payloads.task_e0?.expert, 'e0');
    assert.equal(payloads.task_e1?.expert, 'e1');
    assert.equal(tokensOf(events), CROWD);
    const meta = events.find(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.equal(meta?.meta.stats?.received, 1);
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
      experts: ['e0'],
      draft: { text: `A ${'_'.repeat(BLOCK_TOKENS)}`, spans: [{ id: 's1', start: 2, end: 34 }] },
    });
    assert.deepEqual(await collect(adapter, undefined, controller.signal), []);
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
  it(`stops after the default ${DEFAULT_MAX_ROUNDS} rounds when maxRounds is omitted`, async () => {
    const fake = neverCommitFetch();
    const adapter = new EnsembleInference({
      baseUrl: 'https://crowd.example.com',
      apiKey: 'k',
      fetchImpl: fake.fetchImpl as never,
      pollIntervalMs: 1,
      experts: ['base'],
      config: { minRounds: 99, patience: 99 },
    });
    const events = await collect(adapter);
    assert.equal(fake.submits(), DEFAULT_MAX_ROUNDS);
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
      config: { minRounds: 99, patience: 99 },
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
    assert.ok(performance.now() - startedAt < 500);
  });

  it('accepts a first event that arrives inside the budget', async () => {
    let payload: Payload = {};
    const fetchImpl: FetchImpl = async (url, init) => {
      if (url.endsWith('/crowd/tasks')) {
        payload = (JSON.parse(String(init?.body)) as { payload: Payload }).payload;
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
              CROWD,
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
    assert.equal(tokensOf(events), CROWD);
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
      config: { minRounds: 99, patience: 99 },
    });
    const events: StreamEvent[] = [];
    await assert.rejects(async () => {
      for await (const event of adapter.stream(
        { messages: [{ role: 'user', content: 'hi' }] },
        new AbortController().signal,
      )) {
        events.push(event);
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

describe('EnsembleInference redirect handling', () => {
  function captureErrors(): { logs: unknown[][]; restore: () => void } {
    const logs: unknown[][] = [];
    const original = console.error;
    console.error = (...args: unknown[]) => {
      logs.push(args);
    };
    return {
      logs,
      restore() {
        console.error = original;
      },
    };
  }

  it("uses redirect:'manual' and rejects a 302 submit as crowd_unavailable", async () => {
    const captured = captureErrors();
    const inits: RequestInit[] = [];
    try {
      const fetchImpl: FetchImpl = async (url, init) => {
        inits.push(init ?? {});
        if (url.endsWith('/crowd/tasks')) {
          return new Response('', {
            status: 302,
            headers: { location: 'https://secret.example.com/x?key=supersecret-key' },
          });
        }
        return json({ status: 'done', result: { deltas: [] } });
      };
      const adapter = new EnsembleInference({
        baseUrl: 'https://crowd.example.com',
        apiKey: 'supersecret-key',
        fetchImpl: fetchImpl as never,
        pollIntervalMs: 1,
        maxRounds: 1,
        experts: ['e0'],
      });
      await assert.rejects(() => collect(adapter), /crowd_unavailable/);
      assert.ok(inits.length > 0);
      assert.ok(inits.every((init) => init.redirect === 'manual'));
      assert.ok(
        captured.logs.some(
          (args) => args[0] === 'crowd_ensemble_submit_redirect' && args[1] === 302,
        ),
      );
      const text = JSON.stringify(captured.logs);
      assert.ok(!text.includes('supersecret-key'), 'the API key must not be logged');
      assert.ok(!text.includes('https://'), 'Location / URL must not be logged');
    } finally {
      captured.restore();
    }
  });

  it("uses redirect:'manual' and rejects a 302 poll as crowd_unavailable", async () => {
    const captured = captureErrors();
    const inits: RequestInit[] = [];
    try {
      const fetchImpl: FetchImpl = async (url, init) => {
        inits.push(init ?? {});
        if (url.endsWith('/crowd/tasks')) return json({ taskId: 'task_redirect' });
        return new Response('', {
          status: 302,
          headers: { location: 'https://secret.example.com/x?key=supersecret-key' },
        });
      };
      const adapter = new EnsembleInference({
        baseUrl: 'https://crowd.example.com',
        apiKey: 'supersecret-key',
        fetchImpl: fetchImpl as never,
        pollIntervalMs: 1,
        maxRounds: 1,
        experts: ['e0'],
      });
      await assert.rejects(() => collect(adapter), /crowd_unavailable/);
      assert.ok(inits.length > 1);
      assert.ok(inits.every((init) => init.redirect === 'manual'));
      assert.ok(
        captured.logs.some((args) => args[0] === 'crowd_ensemble_poll_redirect' && args[1] === 302),
      );
      const text = JSON.stringify(captured.logs);
      assert.ok(!text.includes('supersecret-key'), 'the API key must not be logged');
      assert.ok(!text.includes('https://'), 'Location / URL must not be logged');
    } finally {
      captured.restore();
    }
  });

  it('logs a sanitized crowd_ensemble_submit_fetch_failed on a fetch TypeError', async () => {
    const captured = captureErrors();
    try {
      const fetchImpl: FetchImpl = async () => {
        throw new TypeError(
          "redirect mode 'error' is unsupported: https://crowd.example.com/x?key=supersecret-key",
        );
      };
      const adapter = new EnsembleInference({
        baseUrl: 'https://crowd.example.com',
        apiKey: 'supersecret-key',
        fetchImpl: fetchImpl as never,
        pollIntervalMs: 1,
        maxRounds: 1,
        experts: ['e0'],
      });
      await assert.rejects(() => collect(adapter), /crowd_unavailable/);
      const failure = captured.logs.find(
        (args) => args[0] === 'crowd_ensemble_submit_fetch_failed',
      );
      assert.ok(failure, 'the fetch failure must be logged');
      assert.equal(failure[1], 'TypeError');
      const message = String((failure[2] as { message?: string }).message);
      assert.match(message, /<redacted>/);
      assert.ok(!message.includes('supersecret-key'), 'the API key must not be logged');
      assert.ok(!message.includes('https://'), 'URLs must not be logged');
    } finally {
      captured.restore();
    }
  });
});
