/**
 * model-dev の確定仕様を機械可読にしたもの。
 *
 * ここに書かれる値は SPEC.md と 1:1 で対応する。実行環境に依存せず、
 * Node / ブラウザ / CI のどこでも同じ検証が走るように純関数だけを置く。
 */

export const DLLM_ARCHITECTURE = 'qwen3-dllm' as const;
export const LORA_ARCHITECTURE = 'qwen3-dllm-lora' as const;
export const BLOCK_SIZE = 32;
export const CONTEXT_TOKENS = 512;
export const MASK_TOKEN_ID = 151669;
export const ONE_GIB = 1_073_741_824;

/** wasm にデコーディングカーネルが存在する量子化。 */
export const SUPPORTED_QUANTS = ['q4_0', 'q4_1', 'q6_k', 'q8_0'] as const;
export type SupportedQuant = (typeof SUPPORTED_QUANTS)[number];

export const GATE_IDS = [
  'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7',
  'T1', 'T2', 'T3', 'T4', 'T5', 'T6',
  'G0', 'G1', 'G2', 'G3', 'G4', 'G5', 'G6',
] as const;

export interface ModelSpec {
  id: string;
  source: { repo: string; revision: string };
  conversion: {
    arTool: string;
    ggufTool: string;
    architecture: typeof DLLM_ARCHITECTURE;
    quant: SupportedQuant;
    tokenizerModel: 'qwen3';
    maskTokenId: number;
    attentionKeyLength: number;
    tieWordEmbeddings: boolean;
  };
  training: {
    method: 'sft-only';
    responseOnly: boolean;
    lossWeightType: 'scheduler';
    lossNormType: 'token';
    timeEpsilon: number;
    rightShiftLogits: boolean;
    maxLength: number;
    blockSize: number;
    attentionBackend: 'sdpa' | 'flex_attention';
    learningRate: number;
    epochs: number;
    cosine: boolean;
    warmupRatio: number;
  };
  runtime: {
    blockSize: number;
    contextTokens: number;
    maxBytes: number;
  };
  gates: readonly string[];
}

export interface PinnedArtifact {
  modelId: string;
  repo: string;
  revision: string;
  file: string;
  url: string;
  sha256: string;
  maxBytes: number;
}

export type Validation =
  | { ok: true; value: ModelSpec }
  | { ok: false; errors: string[] };

export type ArtifactValidation =
  | { ok: true; value: PinnedArtifact }
  | { ok: false; errors: string[] };

const ID = /^[a-z][a-z0-9-]{1,31}$/;
const SHA256 = /^[0-9a-f]{64}$/;
const REVISION = /^[0-9a-f]{40}$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

export function validateSpec(input: unknown): Validation {
  const errors: string[] = [];
  if (!isRecord(input)) return { ok: false, errors: ['spec must be an object'] };

  const id = input.id;
  if (typeof id !== 'string' || !ID.test(id)) errors.push('id must match ^[a-z][a-z0-9-]{1,31}$');

  const source = input.source;
  if (!isRecord(source)) {
    errors.push('source must be an object');
  } else {
    if (typeof source.repo !== 'string' || source.repo.length === 0) errors.push('source.repo is required');
    if (typeof source.revision !== 'string' || !REVISION.test(source.revision)) {
      errors.push('source.revision must be a 40-hex git commit');
    }
  }

  const conversion = input.conversion;
  if (!isRecord(conversion)) {
    errors.push('conversion must be an object');
  } else {
    if (typeof conversion.arTool !== 'string' || !conversion.arTool.includes('convert.py')) {
      errors.push('conversion.arTool must point to dllm/pipelines/a2d/convert.py');
    }
    if (typeof conversion.ggufTool !== 'string' || !conversion.ggufTool.includes('convert_dllm.py')) {
      errors.push('conversion.ggufTool must point to tools/convert_dllm.py');
    }
    if (conversion.architecture !== DLLM_ARCHITECTURE) {
      errors.push(`conversion.architecture must be ${DLLM_ARCHITECTURE}`);
    }
    if (typeof conversion.quant !== 'string' || !SUPPORTED_QUANTS.includes(conversion.quant as SupportedQuant)) {
      errors.push(`conversion.quant must be one of ${SUPPORTED_QUANTS.join(', ')}`);
    }
    if (conversion.tokenizerModel !== 'qwen3') errors.push("conversion.tokenizerModel must be 'qwen3'");
    if (conversion.maskTokenId !== MASK_TOKEN_ID) errors.push(`conversion.maskTokenId must be ${MASK_TOKEN_ID}`);
    if (conversion.attentionKeyLength !== 128) errors.push('conversion.attentionKeyLength must be 128');
    if (conversion.tieWordEmbeddings !== true) errors.push('conversion.tieWordEmbeddings must be true');
  }

  const training = input.training;
  if (!isRecord(training)) {
    errors.push('training must be an object');
  } else {
    if (training.method !== 'sft-only') errors.push("training.method must be 'sft-only'");
    if (training.responseOnly !== true) errors.push('training.responseOnly must be true');
    if (training.lossWeightType !== 'scheduler') errors.push("training.lossWeightType must be 'scheduler'");
    if (training.lossNormType !== 'token') errors.push("training.lossNormType must be 'token'");
    if (training.timeEpsilon !== 1e-3) errors.push('training.timeEpsilon must be 1e-3');
    if (training.rightShiftLogits !== false) errors.push('training.rightShiftLogits must be false');
    if (training.maxLength !== 512) errors.push('training.maxLength must be 512');
    if (training.blockSize !== BLOCK_SIZE) errors.push('training.blockSize must be 32');
    if (training.attentionBackend !== 'sdpa' && training.attentionBackend !== 'flex_attention') {
      errors.push("training.attentionBackend must be 'sdpa' or 'flex_attention'");
    }
    if (training.learningRate !== 1e-4) errors.push('training.learningRate must be 1e-4');
    if (training.epochs !== 10) errors.push('training.epochs must be 10');
    if (training.cosine !== true) errors.push('training.cosine must be true');
    if (training.warmupRatio !== 0.1) errors.push('training.warmupRatio must be 0.1');
  }

  const runtime = input.runtime;
  if (!isRecord(runtime)) {
    errors.push('runtime must be an object');
  } else {
    if (runtime.blockSize !== BLOCK_SIZE) errors.push('runtime.blockSize must be 32');
    if (runtime.contextTokens !== CONTEXT_TOKENS) errors.push('runtime.contextTokens must be 512');
    if (typeof runtime.maxBytes !== 'number' || !Number.isSafeInteger(runtime.maxBytes) || runtime.maxBytes <= 0 || runtime.maxBytes > ONE_GIB) {
      errors.push('runtime.maxBytes must be a positive integer <= 1 GiB');
    }
  }

  if (!Array.isArray(input.gates)) {
    errors.push('gates must be an array');
  } else {
    const missing = GATE_IDS.filter((gate) => !input.gates?.includes(gate));
    if (missing.length > 0) errors.push(`gates missing: ${missing.join(', ')}`);
    const unknown = input.gates.filter((gate) => typeof gate !== 'string' || !GATE_IDS.includes(gate as (typeof GATE_IDS)[number]));
    if (unknown.length > 0) errors.push(`gates unknown: ${unknown.join(', ')}`);
  }

  return errors.length === 0 ? { ok: true, value: input as unknown as ModelSpec } : { ok: false, errors };
}

export function validateArtifact(input: unknown): ArtifactValidation {
  const errors: string[] = [];
  if (!isRecord(input)) return { ok: false, errors: ['artifact must be an object'] };

  if (typeof input.modelId !== 'string' || !ID.test(input.modelId)) errors.push('modelId is invalid');
  if (typeof input.repo !== 'string' || input.repo.length === 0) errors.push('repo is required');
  if (typeof input.revision !== 'string' || !REVISION.test(input.revision)) errors.push('revision must be 40-hex');
  if (typeof input.file !== 'string' || !input.file.endsWith('.gguf')) errors.push('file must be a .gguf name');
  if (typeof input.sha256 !== 'string' || !SHA256.test(input.sha256)) errors.push('sha256 must be 64-hex');
  if (typeof input.maxBytes !== 'number' || !Number.isSafeInteger(input.maxBytes) || input.maxBytes <= 0 || input.maxBytes > ONE_GIB) {
    errors.push('maxBytes must be <= 1 GiB');
  }
  if (typeof input.url !== 'string' || !input.url.includes(`/resolve/${String(input.revision)}/`)) {
    errors.push('url must pin the immutable revision (/resolve/<40hex>/)');
  }

  return errors.length === 0 ? { ok: true, value: input as unknown as PinnedArtifact } : { ok: false, errors };
}

export interface CommandStep {
  id: string;
  command: string;
  gate: string;
}

/** パイプラインを再現可能なコマンド列として展開する（実行はしない）。 */
export function buildCommandPlan(spec: ModelSpec): CommandStep[] {
  return [
    {
      id: 'convert-ar',
      command: `python ${spec.conversion.arTool} --model_name_or_path ${spec.source.repo} --output_dir .models/a2d/${spec.id}`,
      gate: 'C5',
    },
    {
      id: 'sft',
      command: `accelerate launch ${spec.conversion.arTool.replace('convert.py', 'sft.py')} --block_size ${spec.training.blockSize} --max_length ${spec.training.maxLength} --num_train_epochs ${spec.training.epochs}`,
      gate: 'C1,C2,C3,C4,C6,C7',
    },
    {
      id: 'convert-gguf',
      command: `python3 ${spec.conversion.ggufTool} .models/a2d/${spec.id} dist/${spec.id}.gguf --quant ${spec.conversion.quant}`,
      gate: 'G0,G1,G2,G3,G4,G5,G6',
    },
    {
      id: 'verify-contract',
      command: `node model-dev/scripts/check.mjs model-dev/model.json`,
      gate: 'T1,T2,T3,T4,T5,T6',
    },
  ];
}
