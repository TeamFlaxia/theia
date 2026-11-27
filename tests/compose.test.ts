import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createDeps } from '../src/lib/server/compose.ts';

const baseEnv = {
  THEIA_INFERENCE_MODE: 'crowd',
  CROWD_ORCHESTRATOR_URL: 'https://crowd.example.com',
  CROWD_API_KEY: 'k',
  THEIA_DEMO_DELAY_MS: '0',
};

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

  it('uses one default model for demo and crowd', () => {
    const demo = createDeps({ THEIA_MODEL: 'bad model!' });
    const crowd = createDeps({ ...baseEnv, THEIA_MODEL: 'bad model!' });
    assert.equal(demo.inference.model, crowd.inference.model);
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
    assert.equal(deps.inference.model, 'theia-demo-2b');
  });

  it('rejects out-of-range numeric settings instead of silently clamping', () => {
    const deps = createDeps({ ...baseEnv, THEIA_CROWD_REPLICAS: '100' });
    assert.equal(deps.inference.mode, 'demo');
    assert.equal(deps.degradedReason, 'crowd_config_invalid');
  });
});
