import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { buildSwarmMeta } from '../src/lib/core/demo.ts';
import type { ChatRequest, StreamEvent } from '../src/lib/core/types.ts';
import type { InferencePort } from '../src/lib/ports/inference.ts';
import { FallbackInference } from '../src/lib/adapters/local/fallback-inference.ts';

const request: ChatRequest = { messages: [{ role: 'user', content: 'hi' }] };

function port(
  mode: 'demo' | 'crowd',
  events: StreamEvent[] = [],
  failure?: string,
): InferencePort {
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
