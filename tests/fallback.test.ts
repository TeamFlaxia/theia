import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { FallbackInference } from '../src/lib/adapters/local/fallback-inference.ts';
import { buildSwarmMeta } from '../src/lib/core/demo.ts';
import type { ChatRequest, StreamEvent } from '../src/lib/core/types.ts';
import type { InferencePort } from '../src/lib/ports/inference.ts';

const request: ChatRequest = { messages: [{ role: 'user', content: 'hi' }] };

function port(mode: 'demo' | 'crowd', events: StreamEvent[] = [], failure?: string): InferencePort {
  return {
    mode,
    model: `${mode}-model`,
    async *stream() {
      if (failure) throw new Error(failure);
      for (const event of events) yield event;
    },
  };
}

const meta = (): StreamEvent => ({ type: 'meta', meta: buildSwarmMeta({ model: 'm' }) });

async function collect(fallback: FallbackInference): Promise<StreamEvent[]> {
  const out: StreamEvent[] = [];
  for await (const event of fallback.stream(request, new AbortController().signal)) out.push(event);
  return out;
}

describe('FallbackInference', () => {
  it('reflects the actually used engine on success', async () => {
    const fallback = new FallbackInference(port('crowd', [meta(), { type: 'done' }]), port('demo'));
    const events = await collect(fallback);
    assert.equal(fallback.mode, 'crowd');
    assert.equal(events.length, 2);
  });

  it('falls back before the first event and keeps the notice generic', async () => {
    const fallback = new FallbackInference(
      port('crowd', [], 'connect 10.0.0.5:8788 /secret/path'),
      port('demo', [meta(), { type: 'done' }]),
    );
    const events = await collect(fallback);
    assert.equal(fallback.mode, 'demo');
    const first = events[0];
    assert.ok(first.type === 'meta');
    if (first.type !== 'meta') return;
    assert.equal(first.meta.engine, 'demo');
    assert.match(first.meta.notice ?? '', /crowd_unavailable/);
    assert.ok(!JSON.stringify(events).includes('10.0.0.5'));
    assert.ok(!JSON.stringify(events).includes('secret/path'));
  });

  it('does not restart a stream that already started', async () => {
    const fallback = new FallbackInference(
      {
        ...port('crowd', [meta()]),
        async *stream() {
          yield meta();
          throw new Error('late failure with host 10.0.0.5');
        },
      },
      port('demo', [meta(), { type: 'done' }]),
    );
    const events = await collect(fallback);
    assert.equal(events.length, 2);
    assert.equal(events[1].type, 'error');
    if (events[1].type === 'error') assert.equal(events[1].message, 'crowd_unavailable');
    assert.equal(fallback.mode, 'crowd');
  });

  it('keeps model consistent with the engine actually used', async () => {
    const fallback = new FallbackInference(
      port('crowd', [], 'crowd_unavailable'),
      port('demo', [meta(), { type: 'done' }]),
    );
    const events = await collect(fallback);
    assert.equal(fallback.mode, 'demo');
    assert.equal(fallback.model, 'demo-model');
    assert.ok(events[0].type === 'meta');
    if (events[0].type === 'meta') assert.equal(events[0].meta.model, 'demo-model');
  });

  it('retains the fallback notice on every later meta event', async () => {
    const fallback = new FallbackInference(
      port('crowd', [], 'crowd_unavailable'),
      port('demo', [meta(), meta(), meta(), { type: 'done' }]),
    );
    const events = await collect(fallback);
    const metas = events.filter(
      (event): event is Extract<StreamEvent, { type: 'meta' }> => event.type === 'meta',
    );
    assert.equal(metas.length, 3);
    for (const event of metas) {
      assert.equal(event.meta.engine, 'demo');
      assert.match(event.meta.notice ?? '', /crowd_unavailable/);
    }
  });

  it('emits nothing when aborted after the first event', async () => {
    const controller = new AbortController();
    const fallback = new FallbackInference(
      {
        ...port('crowd', [meta()]),
        async *stream() {
          yield meta();
          controller.abort();
          throw new Error('late failure');
        },
      },
      port('demo', [meta()]),
    );
    const out: StreamEvent[] = [];
    for await (const event of fallback.stream(request, controller.signal)) out.push(event);
    assert.equal(out.length, 1);
    assert.equal(out[0].type, 'meta');
  });

  it('marks the primary as used even when it yields no events', async () => {
    const fallback = new FallbackInference(port('crowd', []), port('demo'));
    const events = await collect(fallback);
    assert.deepEqual(events, []);
    assert.equal(fallback.mode, 'crowd');
  });

  it('does not emit an error after done', async () => {
    const fallback = new FallbackInference(
      {
        ...port('crowd', [{ type: 'done' }]),
        async *stream() {
          yield { type: 'done' };
          throw new Error('too late');
        },
      },
      port('demo', [meta()]),
    );
    const events = await collect(fallback);
    assert.deepEqual(
      events.map((event) => event.type),
      ['done'],
    );
  });

  it('returns nothing when the caller aborts', async () => {
    const controller = new AbortController();
    const fallback = new FallbackInference(
      port('crowd', [], 'crowd_unavailable'),
      port('demo', [meta()]),
    );
    controller.abort();
    const out: StreamEvent[] = [];
    for await (const event of fallback.stream(request, controller.signal)) out.push(event);
    assert.deepEqual(out, []);
  });
});
