import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { describe, it } from 'node:test';

const script = new URL('../scripts/offline-train.mjs', import.meta.url).pathname;

const entries = [
  {
    round: 1,
    canvasVersion: 0,
    expert: 'code',
    confidence: 0.8,
    tokenProbs: [0.8, 0.9],
    ops: [{ kind: 'replace', span: [2, 6], text: 'Crowd', tokenProbs: [0.8, 0.9] }],
    committedText: 'Crowd',
    margin: 0.4,
    support: 2,
    received: 3,
    agreement: 0.75,
    latencyMs: 12,
    timestamp: 1_700_000_000_000,
    conversationId: 'conv_1',
  },
];

function run(args: string[], command = ''): unknown {
  return JSON.parse(
    execFileSync(process.execPath, ['--experimental-strip-types', script, ...args], {
      input: JSON.stringify(entries),
      encoding: 'utf8',
      env: { ...process.env, THEIA_OFFLINE_TRAIN_CMD: command },
    }),
  );
}

describe('offline-train CLI', () => {
  it('emits Rust-compatible JSON when --rust-cli is set', () => {
    const es = run(['--task', 'es', '--rust-cli']) as {
      samples: Array<{ seed?: number }>;
    };
    assert.equal(typeof es.samples[0].seed, 'number');

    const sft = run(['--task', 'sft', '--rust-cli']) as {
      examples?: unknown[];
    };
    assert.ok(Array.isArray(sft.examples));
    assert.ok(sft.examples.length > 0);
  });

  it('prints ES JSON to stdout by default', () => {
    const output = run(['--task', 'es', '--alpha', '0.25']) as {
      task: string;
      alpha: number;
      samples: Array<{ reward: number; committedText: string }>;
    };
    assert.equal(output.task, 'es');
    assert.equal(output.alpha, 0.25);
    assert.equal(output.samples[0].committedText, 'Crowd');
    assert.equal(output.samples[0].reward, 0.8);
  });

  it('prints SFT and GRPO JSON with lr and cache activity x', () => {
    const sft = run(['--task', 'sft', '--lr', '0.0001', '--x', '0.42']) as {
      task: string;
      lr: number;
      x: number;
    };
    assert.equal(sft.task, 'sft');
    assert.equal(sft.lr, 0.0001);
    assert.equal(sft.x, 0.42);

    const grpo = run(['--task', 'grpo', '--lr', '0.0002', '--x', '0.7']) as {
      task: string;
      groups: unknown[];
    };
    assert.equal(grpo.task, 'grpo');
    assert.equal(grpo.groups.length, 1);
  });

  it('pipes the JSON to THEIA_OFFLINE_TRAIN_CMD when configured', () => {
    const piped = run(['--task', 'es'], 'cat');
    const direct = run(['--task', 'es']);
    assert.deepEqual(piped, direct);
  });

  it('rejects zero and negative alpha/lr with a clear error', () => {
    const cases: Array<[string[], string]> = [
      [['--task', 'es', '--alpha', '0'], 'alpha_must_be_positive'],
      [['--task', 'es', '--alpha', '-0.1'], 'alpha_must_be_positive'],
      [['--task', 'sft', '--lr', '0'], 'lr_must_be_positive'],
      [['--task', 'sft', '--lr', '-1'], 'lr_must_be_positive'],
      [['--task', 'grpo', '--lr', '0'], 'lr_must_be_positive'],
      [['--task', 'grpo', '--lr', '-1'], 'lr_must_be_positive'],
    ];
    for (const [args, expected] of cases) {
      const result = spawnSync(process.execPath, ['--experimental-strip-types', script, ...args], {
        input: JSON.stringify(entries),
        encoding: 'utf8',
        env: { ...process.env, THEIA_OFFLINE_TRAIN_CMD: '' },
      });
      assert.notEqual(result.status, 0, `must reject ${args.join(' ')}`);
      assert.match(result.stderr, new RegExp(expected));
    }
    // x は負や 0 でもよい（学習率とは別の入力）。
    assert.equal((run(['--task', 'sft', '--x', '0']) as { x: number }).x, 0);
  });
});
