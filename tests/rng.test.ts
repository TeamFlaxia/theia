import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { SplitMix64 } from '../src/lib/adapters/crowd/rng.ts';

describe('SplitMix64', () => {
  it('matches the Rust next_u64 test vectors', () => {
    const zero = new SplitMix64(0n);
    assert.equal(zero.nextU64(), 0xe220a8397b1dcdafn);
    assert.equal(zero.nextU64(), 0x6e789e6aa1b965f4n);
    assert.equal(zero.nextU64(), 0x6c45d188009454fn);

    const answer = new SplitMix64(42n);
    assert.equal(answer.nextU64(), 0xbdd732262feb6e95n);
  });

  it('draws uniforms in [0, 1)', () => {
    const rng = new SplitMix64(0n);
    for (let i = 0; i < 1000; i++) {
      const value = rng.nextF32();
      assert.ok(value >= 0 && value < 1, `value out of range: ${value}`);
    }
  });

  it('fills the same Float32Array for the same seed', () => {
    const a = new Float32Array(128);
    const b = new Float32Array(128);
    new SplitMix64(7n).fillNormal(a);
    new SplitMix64(7n).fillNormal(b);
    assert.deepEqual(a, b);
  });

  it('fills different Float32Arrays for different seeds', () => {
    const a = new Float32Array(64);
    const b = new Float32Array(64);
    new SplitMix64(1n).fillNormal(a);
    new SplitMix64(2n).fillNormal(b);
    assert.notDeepEqual(a, b);
  });

  it('matches Rust f32 bits for Box–Muller samples', () => {
    const out = new Float32Array(4);
    new SplitMix64(7n).fillNormal(out);
    const bits = new DataView(new ArrayBuffer(4));
    const expected = [0x3faeb812, 0xbecb0534, 0x3b936a9d, 0xbf14a30c];
    for (let i = 0; i < out.length; i++) {
      bits.setFloat32(0, out[i]);
      assert.equal(bits.getUint32(0), expected[i], `sample ${i} differs from Rust`);
    }
  });

  it('only produces finite normals', () => {
    const out = new Float32Array(256);
    const rng = new SplitMix64(0n);
    rng.fillNormal(out);
    assert.ok(out.every(Number.isFinite), 'fillNormal produced a non-finite value');
    for (let i = 0; i < 256; i++) assert.ok(Number.isFinite(rng.nextNormal()));
  });
});
