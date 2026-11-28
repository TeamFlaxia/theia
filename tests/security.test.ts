import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  clampMaxSteps,
  corsHeaders,
  isAllowedOrigin,
  isRequestOriginAllowed,
  isSafeTaskId,
  sanitizeError,
  validateBaseUrl,
  validateModelId,
} from '../src/lib/server/security.ts';

describe('validateBaseUrl', () => {
  it('normalizes a valid https root and strips /crowd', () => {
    assert.equal(validateBaseUrl('https://crowd.example.com/crowd/'), 'https://crowd.example.com');
    assert.equal(validateBaseUrl(' https://crowd.example.com '), 'https://crowd.example.com');
  });

  it('rejects non-https, userinfo, paths, queries, hashes and non-standard ports', () => {
    for (const url of [
      'http://crowd.example.com',
      'https://user:pass@crowd.example.com',
      'https://crowd.example.com/api',
      'https://crowd.example.com?x=1',
      'https://crowd.example.com/#x',
      'https://crowd.example.com:8443',
      '',
      'not a url',
    ]) {
      assert.throws(() => validateBaseUrl(url), `must reject ${url}`);
    }
  });

  it('enforces an optional host allowlist', () => {
    assert.equal(
      validateBaseUrl('https://crowd.example.com', ['crowd.example.com']),
      'https://crowd.example.com',
    );
    assert.throws(() => validateBaseUrl('https://evil.example.com', ['crowd.example.com']));
  });
});

describe('request field validation', () => {
  it('clamps maxSteps to a safe finite integer', () => {
    assert.equal(clampMaxSteps(undefined), undefined);
    assert.equal(clampMaxSteps(8), 8);
    assert.equal(clampMaxSteps(8.9), 8);
    assert.equal(clampMaxSteps(0), undefined);
    assert.equal(clampMaxSteps(-1), undefined);
    assert.equal(clampMaxSteps(257), 256);
    assert.equal(clampMaxSteps(Number.POSITIVE_INFINITY), undefined);
    assert.equal(clampMaxSteps(Number.NaN), undefined);
    assert.equal(clampMaxSteps('8' as unknown as number), undefined);
  });

  it('accepts only simple model ids', () => {
    assert.equal(validateModelId('qwen-dlm-4b'), true);
    assert.equal(validateModelId('theia.dlm_06b:v2'), true);
    for (const bad of ['', 'a\nb', '<script>', 'a'.repeat(129), ' spaces ']) {
      assert.equal(validateModelId(bad), false, `must reject ${JSON.stringify(bad)}`);
    }
  });

  it('rejects dot-segments and separators in task ids', () => {
    for (const bad of ['..', '.', '../x', 'a/b', 'a b', '', 'x?y', 'x#y']) {
      assert.equal(isSafeTaskId(bad), false, `must reject ${bad}`);
    }
    assert.equal(isSafeTaskId('task_01-abc'), true);
  });
});

describe('error sanitization', () => {
  it('never leaks the upstream message, host or stack', () => {
    const error = new Error('connect ECONNREFUSED 10.0.0.5:8788\n at secret/path');
    const message = sanitizeError(error);
    assert.equal(message, 'crowd_unavailable');
    assert.ok(!message.includes('10.0.0.5'));
    assert.ok(!message.includes('secret/path'));
  });

  it('maps known error names to stable codes', () => {
    assert.equal(sanitizeError({ name: 'CrowdUnavailableError' }), 'crowd_unavailable');
    assert.equal(sanitizeError(new TypeError('x')), 'internal_error');
    assert.equal(sanitizeError(undefined), 'internal_error');
  });
});

describe('CORS', () => {
  it('echoes only the configured origin', () => {
    const allowed = 'https://app.example.com';
    assert.equal(corsHeaders(allowed, allowed)['access-control-allow-origin'], allowed);
    assert.equal(
      corsHeaders('https://evil.example.com', allowed)['access-control-allow-origin'],
      undefined,
    );
    assert.equal(corsHeaders(undefined, allowed)['access-control-allow-origin'], undefined);
    assert.equal(corsHeaders('https://evil.example.com')['access-control-allow-origin'], '*');
  });

  it('matches origins exactly', () => {
    assert.equal(isAllowedOrigin('https://app.example.com', 'https://app.example.com'), true);
    assert.equal(isAllowedOrigin('https://app.example.com.evil', 'https://app.example.com'), false);
    assert.equal(isAllowedOrigin(undefined, undefined), true);
  });

  it('allows Origin-less safe requests but never an unauthenticated write', () => {
    const allowed = 'https://app.example.com';
    assert.equal(isRequestOriginAllowed(undefined, 'GET', allowed), true);
    assert.equal(isRequestOriginAllowed(undefined, 'HEAD', allowed), true);
    assert.equal(isRequestOriginAllowed(undefined, 'POST', allowed), false);
    assert.equal(isRequestOriginAllowed(undefined, 'DELETE', allowed), false);
    assert.equal(isRequestOriginAllowed('https://evil.example.com', 'GET', allowed), false);
    assert.equal(isRequestOriginAllowed('https://evil.example.com', 'POST', allowed), false);
    assert.equal(isRequestOriginAllowed(allowed, 'POST', allowed), true);
    assert.equal(isRequestOriginAllowed('https://evil.example.com', 'OPTIONS', allowed), true);
    assert.equal(isRequestOriginAllowed(undefined, 'POST'), true);
  });
});
