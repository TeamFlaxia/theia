/**
 * model-dev の仕様検証 CLI。
 * `npm run validate:spec` から呼ばれ、model.json が確定仕様に従うかを検査する。
 */
import { readFileSync } from 'node:fs';
import { validateSpec } from '../src/spec.ts';

const path = process.argv[2] ?? 'model-dev/model.json';
let parsed;
try {
  parsed = JSON.parse(readFileSync(path, 'utf8'));
} catch (error) {
  console.error(`[model-dev] cannot read ${path}: ${error.message}`);
  process.exit(1);
}

const result = validateSpec(parsed);
if (!result.ok) {
  for (const message of result.errors) console.error(`[model-dev] ${message}`);
  process.exit(1);
}
console.log(`[model-dev] spec OK: ${result.value.id} (${result.value.conversion.quant})`);
