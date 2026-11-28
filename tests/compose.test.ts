import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createDeps, type TheiaDeps } from '../src/lib/server/compose.ts';

const baseEnv = {
  THEIA_INFERENCE_MODE: 'crowd',
  CROWD_ORCHESTRATOR_URL: 'https://crowd.example.com',
  CROWD_API_KEY: 'k',
  THEIA_DEMO_DELAY_MS: '0',
};

/** FallbackInference が包んでいる 1 次アダプタの設定を検査する。 */
interface EnsembleSettings {
  sendExpert?: boolean;
  experts?: string[];
  maxRounds?: number;
  firstEventTimeoutMs?: number;
}

function ensembleOptions(deps: TheiaDeps): EnsembleSettings {
  return (deps.inference as unknown as { primary?: EnsembleSettings }).primary ?? {};
}

describe('compose configuration', () => {
  it('trims the inference mode', () => {
    const deps = createDeps({ ...baseEnv, THEIA_INFERENCE_MODE: ' crowd ' });
    assert.equal(deps.requestedMode, 'crowd');
  });

  it('fails closed when an explicit host allowlist is empty', () => {
    const deps = createDeps({ ...baseEnv, THEIA_CROWD_ALLOWED_HOSTS: ',' });
    assert.equal(deps.inference.mode, 'demo');
    assert.equal(deps.requestedMode, 'crowd');
    assert.match(deps.degradedReason ?? '', /crowd_config_invalid/);
  });

  it('normalizes host case in the allowlist', () => {
    const deps = createDeps({
      ...baseEnv,
      THEIA_CROWD_ALLOWED_HOSTS: 'CROWD.EXAMPLE.COM',
    });
    assert.equal(deps.requestedMode, 'crowd');
    assert.equal(deps.degradedReason, undefined);
  });

  it('keeps demo and Crowd default models separate', () => {
    const demo = createDeps({ THEIA_MODEL: 'bad model!' });
    const crowd = createDeps({ ...baseEnv, THEIA_MODEL: 'bad model!' });
    assert.equal(demo.inference.model, 'theia-demo-2b');
    assert.equal(crowd.inference.model, 'qwen-dlm-4b');
  });

  it('reports a stable reason when the URL is invalid', () => {
    const deps = createDeps({ ...baseEnv, CROWD_ORCHESTRATOR_URL: 'http://crowd.example.com' });
    assert.equal(deps.inference.mode, 'demo');
    assert.equal(deps.degradedReason, 'crowd_config_invalid');
  });

  it('selects the host reducer when THEIA_ENSEMBLE=1', () => {
    const deps = createDeps({
      ...baseEnv,
      THEIA_ENSEMBLE: '1',
      THEIA_ENSEMBLE_EXPERTS: 'code,math',
    });
    assert.equal(deps.requestedMode, 'crowd');
    assert.equal(deps.degradedReason, undefined);
    assert.equal(deps.inference.model, 'qwen-dlm-4b');
  });

  it('rejects out-of-range numeric settings instead of silently clamping', () => {
    const deps = createDeps({ ...baseEnv, THEIA_CROWD_REPLICAS: '100' });
    assert.equal(deps.inference.mode, 'demo');
    assert.equal(deps.degradedReason, 'crowd_config_invalid');
  });

  it('sends expert only when THEIA_ENSEMBLE_SEND_EXPERT=1', () => {
    const off = createDeps({ ...baseEnv, THEIA_ENSEMBLE: '1' });
    assert.equal(ensembleOptions(off).sendExpert, false);
    assert.equal(off.degradedReason, undefined);

    const on = createDeps({
      ...baseEnv,
      THEIA_ENSEMBLE: '1',
      THEIA_ENSEMBLE_SEND_EXPERT: ' 1 ',
    });
    assert.equal(ensembleOptions(on).sendExpert, true);
    assert.equal(on.degradedReason, undefined);
  });

  it('accepts SDK-formatted expert ids', () => {
    const longId = 'a'.repeat(51);
    const deps = createDeps({
      ...baseEnv,
      THEIA_ENSEMBLE: '1',
      THEIA_ENSEMBLE_EXPERTS: ` code-math , ${longId}`,
    });
    assert.equal(deps.degradedReason, undefined);
    assert.deepEqual(ensembleOptions(deps).experts, ['code-math', longId]);
  });

  it('degrades to demo when an expert id is outside the SDK format', () => {
    for (const experts of [
      'Code',
      'bad id',
      '-code',
      'code-',
      'code--math',
      'a'.repeat(52),
      'コード',
      ',,,',
    ]) {
      const deps = createDeps({ ...baseEnv, THEIA_ENSEMBLE: '1', THEIA_ENSEMBLE_EXPERTS: experts });
      assert.equal(deps.inference.mode, 'demo', experts);
      assert.equal(deps.degradedReason, 'crowd_config_invalid', experts);
    }
  });

  it('validates expert ids even when the ensemble is not enabled', () => {
    const deps = createDeps({ ...baseEnv, THEIA_ENSEMBLE_EXPERTS: 'bad id' });
    assert.equal(deps.inference.mode, 'demo');
    assert.equal(deps.degradedReason, 'crowd_config_invalid');
  });

  it('uses the reduced defaults for the host reducer', () => {
    const deps = createDeps({ ...baseEnv, THEIA_ENSEMBLE: '1' });
    assert.equal(deps.degradedReason, undefined);
    assert.equal(ensembleOptions(deps).maxRounds, 3);
    assert.equal(ensembleOptions(deps).firstEventTimeoutMs, 30_000);
  });

  it('forwards explicit ensemble round and first-event budgets', () => {
    const deps = createDeps({
      ...baseEnv,
      THEIA_ENSEMBLE: '1',
      THEIA_ENSEMBLE_MAX_ROUNDS: '8',
      THEIA_ENSEMBLE_FIRST_EVENT_MS: ' 4500 ',
    });
    assert.equal(deps.degradedReason, undefined);
    assert.equal(ensembleOptions(deps).maxRounds, 8);
    assert.equal(ensembleOptions(deps).firstEventTimeoutMs, 4_500);

    const outOfRange = createDeps({
      ...baseEnv,
      THEIA_ENSEMBLE: '1',
      THEIA_ENSEMBLE_FIRST_EVENT_MS: '0',
    });
    assert.equal(outOfRange.inference.mode, 'demo');
    assert.equal(outOfRange.degradedReason, 'crowd_config_invalid');
  });
});
