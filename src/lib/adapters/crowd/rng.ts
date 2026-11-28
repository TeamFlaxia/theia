//! Deterministic SplitMix64, bit-compatible with the Rust implementation in
//! `friedflaxia-core/src/train/rng.rs`. The federated ES host reconstructs the
//! exact perturbation vector from a seed, so no `Math.random()` here.

const u64View = new DataView(new ArrayBuffer(8));

/** Wrap to an unsigned 64-bit value (the BigInt equivalent of `asBigUint64`). */
function u64(value: bigint): bigint {
  u64View.setBigUint64(0, value);
  return u64View.getBigUint64(0);
}

const GOLDEN_GAMMA = 0x9e37_79b9_7f4a_7c15n;
const MIX_1 = 0xbf58_476d_1ce4_e5b9n;
const MIX_2 = 0x94d0_49bb_1331_11ebn;

/** Matches Rust `core::f64::consts::TAU as f32`. */
const TAU_F32 = Math.fround(2 * Math.PI);
/** Rust: `1.0 / 16_777_216.0` in f32 (exact, 2^-24). */
const UNIT = 2 ** -24;

export class SplitMix64 {
  private state: bigint;

  constructor(seed: bigint | number) {
    this.state = u64(typeof seed === 'number' ? BigInt(seed) : seed);
  }

  /** One wrapping u64 draw, identical to Rust `next_u64()`. */
  nextU64(): bigint {
    this.state = u64(this.state + GOLDEN_GAMMA);
    let z = this.state;
    z = u64((z ^ (z >> 30n)) * MIX_1);
    z = u64((z ^ (z >> 27n)) * MIX_2);
    return z ^ (z >> 31n);
  }

  /** Uniform in [0, 1) from the top 24 bits, as in Rust `next_f32()`. */
  nextF32(): number {
    return Math.fround(Number(this.nextU64() >> 40n) * UNIT);
  }

  /** Standard normal via the same Box–Muller draw order and f32 rounding. */
  nextNormal(): number {
    const u1 = Math.max(this.nextF32(), UNIT);
    const u2 = this.nextF32();
    const r = Math.fround(Math.sqrt(Math.fround(-2 * Math.fround(Math.log(u1)))));
    const angle = Math.fround(TAU_F32 * u2);
    return Math.fround(r * Math.fround(Math.cos(angle)));
  }

  /** Fill `out` with N(0, 1) samples; seed and length fully determine it. */
  fillNormal(out: Float32Array): void {
    for (let i = 0; i < out.length; i++) out[i] = this.nextNormal();
  }
}
