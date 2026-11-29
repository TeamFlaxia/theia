import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  DEFAULT_STOP,
  DEFAULT_TEXT_QUALITY,
  isDegenerateText,
  type StopConfig,
  type StopInput,
  shouldStop,
} from '../src/lib/core/convergence.ts';

function config(overrides: Partial<StopConfig> = {}): StopConfig {
  return { ...DEFAULT_STOP, ...overrides };
}

function input(overrides: Partial<StopInput> = {}): StopInput {
  return {
    round: 1,
    openSpans: 0,
    noCommitStreak: 0,
    spanCount: 1,
    committedText: 'alpha beta gamma',
    ...overrides,
  };
}

describe('isDegenerateText', () => {
  it('rejects punctuation-only and letter-less text', () => {
    assert.equal(isDegenerateText(''), true);
    assert.equal(isDegenerateText(',,,,,,,,,,,,,,,,'), true);
    assert.equal(isDegenerateText('the is:,,,,,,,,,,'), true);
    assert.equal(isDegenerateText('___'), true);
  });

  it('accepts short real words and ignores canvas padding', () => {
    assert.equal(isDegenerateText('alpha'), false);
    assert.equal(isDegenerateText('Crowd'.padEnd(32, '_')), false);
    assert.equal(isDegenerateText('コード'), false);
    assert.equal(isDegenerateText('one two three'), false);
  });

  it('honours configurable thresholds without mutating defaults', () => {
    assert.equal(isDegenerateText('one two', { minAlphaTokens: 3 }), true);
    assert.equal(isDegenerateText('alpha, beta!', { maxPunctuationRatio: 0.1 }), true);
    assert.deepEqual(DEFAULT_TEXT_QUALITY, { minAlphaTokens: 1, maxPunctuationRatio: 0.5 });
    assert.equal(isDegenerateText(',,,,'), true, 'pure: repeated calls agree');
  });
});

describe('shouldStop', () => {
  it('never stops before the minimum round, even at full agreement', () => {
    for (let round = 1; round < DEFAULT_STOP.minStopRounds; round += 1) {
      assert.equal(shouldStop(input({ round }), config()), null);
    }
    assert.equal(shouldStop(input({ round: DEFAULT_STOP.minStopRounds }), config()), 'complete');
  });

  it('does not call a degenerate covered canvas complete', () => {
    const degenerate = input({ committedText: ',,,,,,,,,,,,,,,,,' });
    assert.equal(shouldStop(degenerate, config()), null);
    assert.equal(
      shouldStop({ ...degenerate, round: 4, noCommitStreak: 4 }, config({ minAlphaTokens: 3 })),
      'stalled',
    );
  });

  it('requires a few alphabetic tokens in committed text', () => {
    const singleWord = input({ round: 4, committedText: 'alpha' });
    assert.equal(shouldStop(singleWord, config()), null);
    assert.equal(shouldStop(singleWord, config({ minAlphaTokens: 1 })), 'complete');
  });

  it('still enforces the patience and hard cap after the minimum', () => {
    const open = input({ round: 5, openSpans: 1, noCommitStreak: 3 });
    assert.equal(shouldStop(open, config()), 'stalled');
    assert.equal(
      shouldStop(input({ round: 64, openSpans: 1, noCommitStreak: 0 }), config({ maxRounds: 64 })),
      'max-rounds',
    );
  });
});
