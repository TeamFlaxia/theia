/**
 * Theia →friedflaxia-train の横断 E2E。
 *
 * Theia のコミットログ射影が作った JSON を**実際の Rust CLI** に渡し、
 * ロード可能な LoRA GGUF が出ることを確かめる。Rust 側のスキーマは
 * `friedflaxia/crates/friedflaxia-train/src/main.rs` を読んで合わせた。
 *
 * - `es-lora`: {"alpha": number, "samples": [{"seed": u64, "reward": number}]}
 * - `sft`:     {"lr": number, "examples": [{"x": number[], "logits": number[], "target": number}]}
 * - `grpo`:    {"lr": number, "examples": [..., "sampled": number, "advantage": number]}
 *
 * Rust CLI は未知フィールドを無視するので、Theia 側の既存フィールドは残したまま
 * 必要なフィールドだけを追加する（`rustCli: true`）。
 *
 * cargo が無い／ビルドが失敗した場合は環境依存のスキップにする。ビルド成功後の
 * CLI 終了コード非 0 は「JSON が受理されなかった」＝テスト失敗として扱う。
 */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { after, describe, it, type TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import type { CommitLogEntry } from '../src/lib/server/training-log.ts';
import { toEsRound, toGrpoRound, toSftRound } from '../src/lib/server/training-log.ts';

const testsDir = dirname(fileURLToPath(import.meta.url));

/**
 * ローカル開発では repo の sibling、CI では repo 内の `friedflaxia/` に checkout される。
 * 両方を探し、どちらにも無い場合のみ null を返す（= E2E を skip）。
 */
function findManifest(
  baseDir: string,
  exists: (path: string) => boolean = existsSync,
): string | null {
  const candidates = [
    resolve(baseDir, '..', '..', 'friedflaxia', 'Cargo.toml'),
    resolve(baseDir, '..', 'friedflaxia', 'Cargo.toml'),
  ];
  return candidates.find(exists) ?? null;
}

const manifest = findManifest(testsDir);

describe('friedflaxia Cargo.toml の探索', () => {
  const sibling = resolve(testsDir, '..', '..', 'friedflaxia', 'Cargo.toml');
  const inRepo = resolve(testsDir, '..', 'friedflaxia', 'Cargo.toml');

  it('ローカル開発の sibling checkout を見つける', () => {
    assert.equal(
      findManifest(testsDir, (path) => path === sibling),
      sibling,
    );
  });

  it('CI で repo 内に checkout されたものも見つける', () => {
    assert.equal(
      findManifest(testsDir, (path) => path === inRepo),
      inRepo,
    );
  });

  it('どちらにも無い場合は null を返す', () => {
    assert.equal(
      findManifest(testsDir, () => false),
      null,
    );
  });
});

const workdir = mkdtempSync(join(tmpdir(), 'theia-rust-cli-'));
const adapterFile = join(workdir, 'adapter.gguf');
after(() => rmSync(workdir, { recursive: true, force: true }));

function u32(value: number): Buffer {
  const buffer = Buffer.alloc(4);
  buffer.writeUInt32LE(value >>> 0);
  return buffer;
}

function u64(value: number): Buffer {
  const buffer = Buffer.alloc(8);
  buffer.writeBigUInt64LE(BigInt(value));
  return buffer;
}

function str(value: string): Buffer {
  return Buffer.concat([u64(Buffer.byteLength(value)), Buffer.from(value, 'utf8')]);
}

function f32(value: number): Buffer {
  const buffer = Buffer.alloc(4);
  buffer.writeFloatLE(value);
  return buffer;
}

/**
 * friedflaxia_core::gguf::writer::Writer と同じバイト列の最小アダプタを作る。
 * rank=1 / alpha=64 / expert=code の blk.0.attn_q 一組だけ。
 * A=[in=2, rank=1]、B=[rank=1, out=2] なので Theia の tokenProbs 2 要素を
 * そのまま `x` / `logits` に使える。fixture が無いのでテスト内で生成する。
 */
function minimalAdapter(): Buffer {
  const metadata: Array<[string, Buffer]> = [
    ['general.architecture', Buffer.concat([u32(8), str('qwen3-dllm-lora')])],
    ['qwen3-dllm-lora.rank', Buffer.concat([u32(4), u32(1)])],
    ['qwen3-dllm-lora.alpha', Buffer.concat([u32(6), f32(64)])],
    ['qwen3-dllm-lora.expert', Buffer.concat([u32(8), str('code')])],
  ];
  const tensors = [
    { name: 'blk.0.attn_q.lora_a.weight', dims: [2, 1], data: [0.1, 0.2] },
    { name: 'blk.0.attn_q.lora_b.weight', dims: [1, 2], data: [0.3, 0.4] },
  ];

  const chunks = [
    Buffer.from('GGUF', 'utf8'),
    u32(3), // GGUF v3
    u64(tensors.length),
    u64(metadata.length),
  ];
  for (const [key, value] of metadata) chunks.push(str(key), value);
  let offset = 0;
  for (const tensor of tensors) {
    chunks.push(
      str(tensor.name),
      u32(tensor.dims.length),
      ...tensor.dims.map(u64),
      u32(0), // TensorType::F32
      u64(offset),
    );
    offset += tensor.data.length * 4;
  }
  const header = Buffer.concat(chunks);
  const padding = (32 - (header.length % 32)) % 32;
  return Buffer.concat([
    header,
    Buffer.alloc(padding),
    ...tensors.flatMap((tensor) => tensor.data.map(f32)),
  ]);
}
writeFileSync(adapterFile, minimalAdapter());

function entry(overrides: Partial<CommitLogEntry> = {}): CommitLogEntry {
  return {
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
    ...overrides,
  };
}

let cachedSkipReason: string | null | undefined;
function skipReason(): string | null {
  if (cachedSkipReason !== undefined) return cachedSkipReason;
  if (!manifest) {
    cachedSkipReason = 'friedflaxia の Cargo.toml が見つからない (sibling / repo 内を探索)';
    return cachedSkipReason;
  }
  const version = spawnSync('cargo', ['--version'], { encoding: 'utf8' });
  if (version.error) {
    cachedSkipReason = `cargo が見つからない: ${version.error.message}`;
  } else if (version.status !== 0) {
    cachedSkipReason = `cargo --version が失敗: ${version.stderr.trim()}`;
  } else {
    const build = spawnSync(
      'cargo',
      ['build', '--manifest-path', manifest, '-p', 'friedflaxia-train'],
      {
        encoding: 'utf8',
        timeout: 300_000,
      },
    );
    if (build.error) {
      cachedSkipReason = `cargo build を起動できない: ${build.error.message}`;
    } else if (build.status !== 0) {
      cachedSkipReason = `friedflaxia-train のビルドに失敗:\n${build.stderr.trim()}`;
    } else {
      cachedSkipReason = null;
    }
  }
  return cachedSkipReason;
}

type Command = 'es-lora' | 'sft' | 'grpo';

/** Rust CLI を実行し、出力 GGUF を返す。スキップ時は null。 */
function runRust(t: TestContext, command: Command, payload: unknown): Buffer | null {
  const reason = skipReason();
  if (reason) {
    t.skip(reason);
    return null;
  }
  assert.ok(manifest, 'friedflaxia の Cargo.toml が必要です');
  const roundFile = join(workdir, `${command}.json`);
  const outFile = join(workdir, `${command}.gguf`);
  rmSync(outFile, { force: true });
  writeFileSync(roundFile, `${JSON.stringify(payload, null, 2)}\n`);

  const result = spawnSync(
    'cargo',
    [
      'run',
      '--manifest-path',
      manifest,
      '-p',
      'friedflaxia-train',
      '--',
      command,
      adapterFile,
      roundFile,
      outFile,
    ],
    { encoding: 'utf8', timeout: 300_000 },
  );
  assert.equal(result.error, undefined, `cargo run を起動できない: ${result.error?.message ?? ''}`);
  assert.equal(
    result.status,
    0,
    `${command} が Theia の JSON を受理しなかった:\nstdout: ${result.stdout}\nstderr: ${result.stderr}`,
  );
  return readFileSync(outFile);
}

function assertLoadableAdapter(output: Buffer): void {
  assert.equal(output.subarray(0, 4).toString('ascii'), 'GGUF', 'GGUF magic で始まること');
  assert.ok(output.includes(Buffer.from('qwen3-dllm-lora', 'utf8')), 'architecture が残ること');
}

describe('friedflaxia-train 実 CLI との相互接続', () => {
  it('es-lora: toEsRound の JSON がそのまま受理される', (t) => {
    const payload = toEsRound([entry(), entry({ expert: 'math', margin: 0.5, support: 1 })], 0.01, {
      rustCli: true,
    });
    const output = runRust(t, 'es-lora', payload);
    if (output) assertLoadableAdapter(output);
  });

  it('sft: toSftRound の JSON がそのまま受理される', (t) => {
    const payload = toSftRound([entry()], 0.001, 0.42, { rustCli: true });
    const output = runRust(t, 'sft', payload);
    if (output) assertLoadableAdapter(output);
  });

  it('grpo: toGrpoRound の JSON がそのまま受理される', (t) => {
    const payload = toGrpoRound(
      [entry(), entry({ expert: 'math', margin: 0.2, support: 1 })],
      0.001,
      0.7,
      4,
      { rustCli: true },
    );
    const output = runRust(t, 'grpo', payload);
    if (output) assertLoadableAdapter(output);
  });
});
