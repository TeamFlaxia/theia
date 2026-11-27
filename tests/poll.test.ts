import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { combineSignals, nextPollDelay, withTimeout } from '../src/lib/adapters/crowd/poll.ts';

describe('nextPollDelay', () => {
  it('starts fast and backs off to a cap', () => {
    assert.equal(nextPollDelay(0, 25, 600), 25);
    assert.equal(nextPollDelay(1, 25, 600), 50);
    assert.equal(nextPollDelay(2, 25, 600), 100);
    assert.equal(nextPollDelay(3, 25, 600), 200);
    assert.equal(nextPollDelay(4, 25, 600), 400);
    assert.equal(nextPollDelay(5, 25, 600), 600);
    assert.equal(nextPollDelay(99, 25, 600), 600);
  });

  it('never returns a non-positive or non-finite delay', () => {
    assert.equal(nextPollDelay(0, 0, 0), 1);
    assert.equal(nextPollDelay(0, Number.NaN, 600), 1);
    assert.equal(nextPollDelay(0, -10, 600), 1);
  });
});

describe('combineSignals', () => {
  it('aborts when any parent aborts', () => {
    const a = new AbortController();
    const b = new AbortController();
    const combined = combineSignals(a.signal, b.signal);
    b.abort();
    assert.equal(combined.signal.aborted, true);
    combined.clear();
  });

  it('stops listening after clear', () => {
    const a = new AbortController();
    const b = new AbortController();
    const combined = combineSignals(a.signal, b.signal);
    combined.clear();
    a.abort();
    assert.equal(combined.signal.aborted, false);
  });

  it('handles an already-aborted parent', () => {
    const a = new AbortController();
    a.abort();
    const combined = combineSignals(a.signal, new AbortController().signal);
    assert.equal(combined.signal.aborted, true);
    combined.clear();
  });
});

describe('withTimeout', () => {
  it('aborts after the timeout and can be cleared', async () => {
    const parent = new AbortController();
    const timed = withTimeout(parent.signal, 5);
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(timed.signal.aborted, true);
    timed.clear();
    assert.equal(parent.signal.aborted, false);
  });

  it('propagates a parent abort immediately', () => {
    const parent = new AbortController();
    const timed = withTimeout(parent.signal, 10_000);
    parent.abort();
    assert.equal(timed.signal.aborted, true);
    timed.clear();
  });

  it('does not abort when cleared before expiry', async () => {
    const parent = new AbortController();
    const timed = withTimeout(parent.signal, 20);
    timed.clear();
    await new Promise((resolve) => setTimeout(resolve, 40));
    assert.equal(timed.signal.aborted, false);
  });
});
