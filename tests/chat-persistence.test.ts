import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  type Conversation,
  isConversation,
  parsePersisted,
  STORAGE_KEY,
} from '../src/lib/chat/persistence.ts';

function conversation(overrides: Partial<Conversation> = {}): Conversation {
  return {
    id: 'conv_ok',
    title: 'hello',
    messages: [
      { id: 'msg_user', role: 'user', content: 'hi', createdAt: 1 },
      { id: 'msg_ai', role: 'assistant', content: 'hello', createdAt: 2 },
    ],
    createdAt: 1,
    updatedAt: 2,
    ...overrides,
  };
}

function stored(conversations: unknown, activeId: unknown = 'conv_ok'): string {
  return JSON.stringify({ conversations, activeId });
}

describe('localStorage conversation validation', () => {
  it('uses the existing storage key', () => {
    assert.equal(STORAGE_KEY, 'theia.conversations.v1');
  });

  it('keeps well-formed conversations and a valid active id', () => {
    const result = parsePersisted(stored([conversation()]));
    assert.deepEqual(result.conversations, [conversation()]);
    assert.equal(result.activeId, 'conv_ok');
    assert.equal(isConversation(conversation()), true);
  });

  it('drops a conversation whose message content is not a string', () => {
    const broken = conversation({
      id: 'conv_broken',
      messages: [{ id: 'msg_bad', role: 'assistant', content: { text: 'oops' } } as never],
    });
    assert.equal(isConversation(broken), false);
    assert.deepEqual(parsePersisted(stored([broken])).conversations, []);
  });

  it('rejects unknown or missing roles and non-object messages', () => {
    for (const messages of [
      [{ role: 'tool', content: 'x' }],
      [{ content: 'x' }],
      [null],
      ['hello'],
      [[]],
    ]) {
      const candidate = conversation({ messages: messages as never });
      assert.equal(isConversation(candidate), false, `must reject ${JSON.stringify(messages)}`);
    }
  });

  it('rejects unsafe message ids and non-finite timestamps', () => {
    for (const message of [
      { id: '<img src=x>', role: 'user', content: 'x' },
      { id: 'x'.repeat(129), role: 'user', content: 'x' },
      { id: 'msg_ok', role: 'user', content: 'x', createdAt: Number.NaN },
      { id: 'msg_ok', role: 'user', content: 'x', createdAt: 'now' },
    ]) {
      assert.equal(isConversation(conversation({ messages: [message as never] })), false);
    }
  });

  it('rejects unsafe conversation ids, titles and timestamps', () => {
    assert.equal(isConversation(conversation({ id: '../secret' })), false);
    assert.equal(isConversation(conversation({ title: 42 as never })), false);
    assert.equal(isConversation(conversation({ createdAt: Number.POSITIVE_INFINITY })), false);
    assert.equal(isConversation({ ...conversation(), messages: 'nope' }), false);
    assert.equal(isConversation(null), false);
  });

  it('drops only the corrupt conversation and repairs the active id', () => {
    const good = conversation();
    const broken = conversation({
      id: 'conv_broken',
      messages: [{ role: 'assistant', content: 123 } as never],
    });
    const result = parsePersisted(stored([good, broken], 'conv_broken'));
    assert.deepEqual(result.conversations, [good]);
    assert.equal(result.activeId, 'conv_ok');
  });

  it('survives malformed JSON and non-array payloads without throwing', () => {
    assert.deepEqual(parsePersisted('{oops'), { conversations: [], activeId: null });
    assert.deepEqual(parsePersisted('null'), { conversations: [], activeId: null });
    assert.deepEqual(parsePersisted(stored('nope')), { conversations: [], activeId: null });
    assert.deepEqual(parsePersisted(undefined), { conversations: [], activeId: null });
  });
});
