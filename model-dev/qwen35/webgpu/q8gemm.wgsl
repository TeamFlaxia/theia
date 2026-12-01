// Q8_0 dequantizing GEMM: out[t][r] = sum_k act[t][k] * (wq[r][k] * ws[r][k/32])
// Weights stay Q8_0 (i8 + per-32-block f32 scale); dequantization happens in
// shared memory so each weight is unpacked once per 32-token tile.
struct Dims {
  rows: u32,
  cols: u32,
  tokens: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> wq: array<u32>;
@group(0) @binding(2) var<storage, read> ws: array<f32>;
@group(0) @binding(3) var<storage, read> act: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

const TN: u32 = 32u; // rows per workgroup
const TM: u32 = 32u; // tokens per workgroup
const BK: u32 = 32u; // columns per step (one Q8 block)
const STRIDE: u32 = BK + 1u;

var<workgroup> aTile: array<f32, 32u * STRIDE>;
var<workgroup> wTile: array<f32, 32u * STRIDE>;

fn unpack(packed: u32, lane: u32) -> i32 {
  let byte = (packed >> (lane * 8u)) & 0xffu;
  return select(i32(byte) - 256, i32(byte), byte < 128u);
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let row0 = wid.x * TN;
  let tok0 = wid.y * TM;
  let blocks = dims.cols / 32u;
  let quads = dims.cols / 4u;

  // 8 threads per token, 4 rows each.
  let token_local = tid / 8u;
  let row_group = tid % 8u;
  let token = tok0 + token_local;

  var acc: array<f32, 4>;
  for (var j = 0u; j < 4u; j = j + 1u) {
    acc[j] = 0.0;
  }

  let load_a = tid;              // 4 elements per thread over 1024
  let load_w = tid;

  for (var bb = 0u; bb < blocks; bb = bb + 1u) {
    let k0 = bb * BK;

    // Activations: 32 tokens x 32 columns.
    for (var n = 0u; n < 4u; n = n + 1u) {
      let idx = load_a + n * 256u;
      let t = idx / BK;
      let k = idx % BK;
      let gt = tok0 + t;
      aTile[t * STRIDE + k] = select(0.0, act[gt * dims.cols + k0 + k], gt < dims.tokens);
    }

    // Weights: 32 rows x 32 columns, dequantized once.
    for (var n = 0u; n < 4u; n = n + 1u) {
      let idx = load_w + n * 256u;
      let r = idx / BK;
      let k = idx % BK;
      let gr = row0 + r;
      if (gr < dims.rows) {
        let packed = wq[gr * quads + k0 / 4u + k / 4u];
        wTile[r * STRIDE + k] = f32(unpack(packed, k % 4u)) * ws[gr * blocks + bb];
      } else {
        wTile[r * STRIDE + k] = 0.0;
      }
    }

    workgroupBarrier();
    for (var k = 0u; k < BK; k = k + 1u) {
      let a = aTile[token_local * STRIDE + k];
      for (var j = 0u; j < 4u; j = j + 1u) {
        acc[j] = acc[j] + a * wTile[(row_group * 4u + j) * STRIDE + k];
      }
    }
    workgroupBarrier();
  }

  for (var j = 0u; j < 4u; j = j + 1u) {
    let gr = row0 + row_group * 4u + j;
    if (gr < dims.rows && token < dims.tokens) {
      out[token * dims.rows + gr] = acc[j];
    }
  }
}
