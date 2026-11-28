#!/usr/bin/env node
/**
 * コミットログ（JSON 配列）からオフタイム学習ジョブへ渡す JSON を生成する。
 *
 * 既定は stdout に JSON を出すだけ。THEIA_OFFLINE_TRAIN_CMD を設定したときだけ
 * そのコマンドへ JSON を stdin で渡す（推論パスからは呼ばない）。
 *
 *   node --experimental-strip-types scripts/offline-train.mjs \
 *     --task es --alpha 0.01 --input /path/to/commit-log.json
 */
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { toEsRound, toGrpoRound, toSftRound } from '../src/lib/server/training-log.ts';

const USAGE = `Usage: offline-train.mjs [options]
  --task <es|sft|grpo>  default: es
  --input <path|->      commit log JSON array; - = stdin (default)
  --alpha <number>      ES step size (default: 0.01)
  --lr <number>         SFT / GRPO learning rate (default: 0.0001)
  --x <number>          caller-supplied cache activity (default: 0)
  --group-size <number> GRPO samples per group (default: 4)
  --rust-cli            emit JSON accepted by friedflaxia-train directly
`;

function fail(message) {
  process.stderr.write(`${message}\n`);
  process.exit(1);
}

function readNumber(raw, label, positive = false) {
  const value = Number(raw);
  if (!Number.isFinite(value)) fail(`invalid_${label}`);
  // Rust CLI の alpha / lr は正の有限値必須。0 や負値はここで落とす。
  if (positive && value <= 0) fail(`${label}_must_be_positive`);
  return value;
}

function parseArgs(argv) {
  const options = {
    task: 'es',
    input: '-',
    alpha: 0.01,
    lr: 0.0001,
    x: 0,
    groupSize: 4,
    rustCli: false,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index];
    if (token === '--rust-cli') {
      options.rustCli = true;
      continue;
    }
    if (token === '--help' || token === '-h') {
      process.stdout.write(USAGE);
      process.exit(0);
    }
    const separator = token.indexOf('=');
    const name = separator === -1 ? token : token.slice(0, separator);
    const value = separator === -1 ? argv[index + 1] : token.slice(separator + 1);
    if (separator === -1) index += 1;
    if (value === undefined || value.startsWith('--')) fail(`missing_value:${name}`);
    switch (name) {
      case '--task':
        options.task = value;
        break;
      case '--input':
        options.input = value;
        break;
      case '--alpha':
        options.alpha = readNumber(value, 'alpha', true);
        break;
      case '--lr':
        options.lr = readNumber(value, 'lr', true);
        break;
      case '--x':
        options.x = readNumber(value, 'x');
        break;
      case '--group-size':
        options.groupSize = readNumber(value, 'group_size');
        break;
      default:
        fail(`unknown_option:${name}`);
    }
  }
  return options;
}

function payloadFor(options, entries) {
  switch (options.task) {
    case 'es':
      return { task: 'es', ...toEsRound(entries, options.alpha, { rustCli: options.rustCli }) };
    case 'sft':
      return toSftRound(entries, options.lr, options.x, { rustCli: options.rustCli });
    case 'grpo':
      return toGrpoRound(entries, options.lr, options.x, options.groupSize, {
        rustCli: options.rustCli,
      });
    default:
      return fail('unknown_task');
  }
}

const options = parseArgs(process.argv.slice(2));
const raw = readFileSync(options.input === '-' ? 0 : options.input, 'utf8');
const decoded = JSON.parse(raw);
const entries = Array.isArray(decoded) ? decoded : decoded?.entries;
if (!Array.isArray(entries)) fail('invalid_commit_log');
const json = `${JSON.stringify(payloadFor(options, entries), null, 2)}\n`;

const command = process.env.THEIA_OFFLINE_TRAIN_CMD?.trim();
if (!command) {
  process.stdout.write(json);
} else {
  // 設定値はオペレータが管理する信頼済みの文字列。引数付きコマンドを許すため shell を使う。
  const child = spawn(command, { shell: true, stdio: ['pipe', 'inherit', 'inherit'] });
  child.on('error', (error) => {
    process.stderr.write(`offline_train_failed: ${error.message}\n`);
    process.exitCode = 1;
  });
  child.on('exit', (code, signal) => {
    process.exitCode = code ?? (signal ? 1 : 0);
  });
  child.stdin.end(json);
}
