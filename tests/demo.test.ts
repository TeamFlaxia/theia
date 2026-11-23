import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { parseMessage } from '../src/lib/chat/markdown.ts';
import { buildSwarmMeta, chunkText, composeReply, progressMeta } from '../src/lib/core/demo.ts';

describe('composeReply', () => {
  it('references the user prompt', () => {
    const reply = composeReply([{ role: 'user', content: 'テスト用の質問です' }]);
    assert.match(reply, /テスト用の質問です/);
  });

  it('switches to English for ASCII prompts', () => {
    const reply = composeReply([{ role: 'user', content: 'hello there' }]);
    assert.match(reply, /Theia/);
    assert.match(reply, /demo engine/i);
  });
});

describe('chunkText', () => {
  it('reassembles to the original text', () => {
    const text =
      'こんにちは。Theia は分散推論をします。\n\n- one\n- two\n\n```ts\nconst x = 1;\n```';
    assert.equal(chunkText(text).join(''), text);
  });
});

describe('swarm meta', () => {
  it('builds one node per path', () => {
    const meta = buildSwarmMeta({ paths: 4 });
    assert.equal(meta.paths, 4);
    assert.equal(meta.nodes.length, 4);
    assert.equal(meta.engine, 'demo');
  });

  it('advances progress without throwing', () => {
    const meta = buildSwarmMeta({ paths: 6 });
    const progressed = progressMeta(meta, 0.5);
    assert.ok(progressed.merge.steps.length >= 1);
    assert.ok(progressed.merge.steps.length <= meta.merge.steps.length);
    assert.ok(progressed.nodes.every((node) => node.confidence <= 1));
  });
});

describe('parseMessage', () => {
  it('parses headings, lists, and code fences', () => {
    const blocks = parseMessage('### 見出し\n\n- a\n- b\n\n```ts\nconst x = 1;\n```');
    assert.ok(blocks.some((block) => block.type === 'heading'));
    assert.ok(blocks.some((block) => block.type === 'list'));
    assert.ok(blocks.some((block) => block.type === 'code'));
    const code = blocks.find((block) => block.type === 'code');
    assert.equal(code && code.type === 'code' ? code.content : '', 'const x = 1;');
  });
});
