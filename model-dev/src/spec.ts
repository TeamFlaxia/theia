/**
 * Legacy Qwen3-0.6B model-dev spec (SFT pipeline).
 * The Qwen3.5 zero-shot artifact has its own spec/check in model-dev/qwen35/.
 */
/**
 * model-dev の確定仕様（SPEC.md と 1:1）。
 * 実行環境に依存せず、Node / CI のどこでも同じ検証が走る純関数だけを置く。
 */

export const DLLM_ARCHITECTURE = 'qwen3-dllm' as const;
export const LORA_ARCHITECTURE = 'qwen3-dllm-lora' as const;
export const CONVERT_AR_TOOL = 'dllm/pipelines/a2d/convert.py' as const;
export const CONVERT_GGUF_TOOL = '../friedflaxia/tools/convert_dllm.py' as const;
export const SFT_TOOL = 'examples/a2d/bd3lm/sft.py' as const;
export const CHECK_TOOL = 'model-dev/scripts/check.mjs' as const;

export const BLOCK_SIZE = 32;
export const CONTEXT_TOKENS = 512;
export const MASK_TOKEN_ID = 151669;
export const IM_START_ID = 151644;
export const IM_END_ID = 151645;
export const BOS_PAD_ID = 151643;
export const ATTENTION_KEY_LENGTH = 128;
export const GLOBAL_BATCH = 2048;
export const ONE_GIB = 1_073_741_824;
export const SIZE_TARGET_MIN = 375_809_638; // 0.35 GiB
export const SIZE_TARGET_MAX = 912_680_550; // 0.85 GiB

/** convert_dllm.py が実際に生成できる量子化。 */
export const EMIT_QUANTS = ['q4_0', 'q8_0'] as const;
/** wasm がデコードできる量子化（生成はできないものを含む）。 */
export const DECODE_QUANTS = ['q4_0', 'q4_1', 'q6_k', 'q8_0'] as const;
export type EmitQuant = (typeof EMIT_QUANTS)[number];

export const GATE_IDS = [
  'C1',
  'C2',
  'C3',
  'C4',
  'C5',
  'C6',
  'C7',
  'T1',
  'T2',
  'T3',
  'T4',
  'T5',
  'T6',
  'G0',
  'G1',
  'G2',
  'G3',
  'G4',
  'G5',
  'G6',
] as const;

/** 各ゲートが「どこで何を確認するか」。check.mjs --contract がこの定義を検査する。 */
export const GATE_DEFINITIONS: Record<(typeof GATE_IDS)[number], string> = {
  C1: 'SFT loss is finite and masked positions only',
  C2: 'p_mask == t and weight ~= 1/t under LinearAlphaScheduler',
  C3: 'BD3LM attends only inside the current clean block',
  C4: 'top-1 matches the right-shift-free recipe',
  C5: 'bidirectional invariance tests (a2d + bd3lm)',
  C6: 'confidence calibration ECE <= 0.05',
  C7: 'EOS and mask token handling',
  T1: 'tokenProbs length equals op token count',
  T2: 'geomean >= confidence keeps self-report',
  T3: 'same snapshot yields deterministic deltas',
  T4: 'baseVersion and round match host stamps',
  T5: 'expert matches loraExpert()',
  T6: 'node delta passes isTheiaDelta',
  G0: 'pinned sha256/byte size match the artifact',
  G1: 'new Model(bytes) reports the expected architecture',
  G2: "token_id('<|mask|>') === 151669",
  G3: 'denoise_topk row-major shape and monotonic probabilities',
  G4: 'denoise_step full logits top-8 agree with topK',
  G5: 'HF bf16 reference top-1 agreement',
  G6: 'EOS post-processing',
};

export interface ModelSpec {
  id: string;
  source: { repo: string; revision: string };
  conversion: {
    architecture: typeof DLLM_ARCHITECTURE;
    quant: EmitQuant;
    tokenizerModel: 'qwen3';
    attentionKeyLength: number;
    tieWordEmbeddings: boolean;
  };
  tokens: { mask: number; imStart: number; imEnd: number; bosPad: number };
  training: {
    method: 'sft-only';
    responseOnly: boolean;
    lossWeightType: 'scheduler';
    lossNormType: 'token';
    lossWeightFormula: string;
    timeEpsilon: number;
    rightShiftLogits: boolean;
    appendEOSBlock: boolean;
    maxLength: number;
    blockSize: number;
    attentionBackend: 'sdpa' | 'flex_attention';
    learningRate: number;
    epochs: number;
    cosine: boolean;
    warmupRatio: number;
    globalBatch: number;
    bf16: boolean;
  };
  runtime: { blockSize: number; contextTokens: number; maxBytes: number };
  sizeTarget: { minBytes: number; maxBytes: number };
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

export interface CommandStep {
  id: string;
  cwd: string;
  argv: readonly string[];
  /** 表示用。argv から組み立てる。 */
  command: string;
  gate: string;
}

export type Validation = { ok: true; value: ModelSpec } | { ok: false; errors: string[] };
export type ArtifactValidation =
  | { ok: true; value: PinnedArtifact }
  | { ok: false; errors: string[] };
export type PinValidation = { ok: true } | { ok: false; errors: string[] };

const ID = /^[a-z][a-z0-9._-]{1,63}$/;
const HF_REPO =
  /^[A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?\/[A-Za-z0-9](?:[A-Za-z0-9_.-]*[A-Za-z0-9])?$/;
const FILE = /^[A-Za-z0-9_.-]+\.gguf$/;

const SPEC_KEYS = [
  'id',
  'source',
  'conversion',
  'tokens',
  'training',
  'runtime',
  'sizeTarget',
  'gates',
];
const ARTIFACT_KEYS = ['modelId', 'repo', 'revision', 'file', 'url', 'sha256', 'maxBytes'];

function unknownKeys(value: Record<string, unknown>, allowed: readonly string[]): string[] {
  return Object.keys(value).filter((key) => !allowed.includes(key));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

function isHex(value: unknown, length: number): boolean {
  return typeof value === 'string' && new RegExp(`^[0-9a-f]{${length}}$`).test(value);
}

export function validateSpec(input: unknown): Validation {
  const errors: string[] = [];
  if (!isRecord(input)) return { ok: false, errors: ['spec must be an object'] };
  for (const key of unknownKeys(input, SPEC_KEYS)) errors.push(`unknown spec key: ${key}`);

  if (typeof input.id !== 'string' || !ID.test(input.id)) errors.push('id is invalid');

  const source = input.source;
  if (!isRecord(source)) {
    errors.push('source must be an object');
  } else {
    if (typeof source.repo !== 'string' || !HF_REPO.test(source.repo) || source.repo.includes('..'))
      errors.push('source.repo must be owner/name without dot segments');
    if (!isHex(source.revision, 40)) errors.push('source.revision must be a 40-hex git commit');
  }

  const conversion = input.conversion;
  if (!isRecord(conversion)) {
    errors.push('conversion must be an object');
  } else {
    if (conversion.architecture !== DLLM_ARCHITECTURE)
      errors.push(`architecture must be ${DLLM_ARCHITECTURE}`);
    if (
      typeof conversion.quant !== 'string' ||
      !EMIT_QUANTS.includes(conversion.quant as EmitQuant)
    ) {
      errors.push(`quant must be one of ${EMIT_QUANTS.join(', ')}`);
    }
    if (conversion.tokenizerModel !== 'qwen3') errors.push("tokenizerModel must be 'qwen3'");
    if (conversion.attentionKeyLength !== ATTENTION_KEY_LENGTH)
      errors.push(`attentionKeyLength must be ${ATTENTION_KEY_LENGTH}`);
    if (conversion.tieWordEmbeddings !== true) errors.push('tieWordEmbeddings must be true');
  }

  const tokens = input.tokens;
  if (!isRecord(tokens)) {
    errors.push('tokens must be an object');
  } else {
    if (tokens.mask !== MASK_TOKEN_ID) errors.push(`tokens.mask must be ${MASK_TOKEN_ID}`);
    if (tokens.imStart !== IM_START_ID) errors.push(`tokens.imStart must be ${IM_START_ID}`);
    if (tokens.imEnd !== IM_END_ID) errors.push(`tokens.imEnd must be ${IM_END_ID}`);
    if (tokens.bosPad !== BOS_PAD_ID) errors.push(`tokens.bosPad must be ${BOS_PAD_ID}`);
  }

  const training = input.training;
  if (!isRecord(training)) {
    errors.push('training must be an object');
  } else {
    if (training.method !== 'sft-only') errors.push("method must be 'sft-only'");
    if (training.responseOnly !== true) errors.push('responseOnly must be true');
    if (training.lossWeightType !== 'scheduler') errors.push("lossWeightType must be 'scheduler'");
    if (training.lossNormType !== 'token') errors.push("lossNormType must be 'token'");
    if (training.lossWeightFormula !== "-α'(t)/(1-α(t)+1e-6)") {
      errors.push("lossWeightFormula must describe -(α'(t)/(1-α(t)+1e-6))");
    }
    if (training.timeEpsilon !== 1e-3) errors.push('timeEpsilon must be 1e-3');
    if (training.rightShiftLogits !== false) errors.push('rightShiftLogits must be false');
    if (training.appendEOSBlock !== true) errors.push('appendEOSBlock must be true');
    if (training.maxLength !== 512) errors.push('maxLength must be 512');
    if (training.blockSize !== BLOCK_SIZE) errors.push('blockSize must be 32');
    if (training.attentionBackend !== 'sdpa' && training.attentionBackend !== 'flex_attention') {
      errors.push("attentionBackend must be 'sdpa' or 'flex_attention'");
    }
    if (training.learningRate !== 1e-4) errors.push('learningRate must be 1e-4');
    if (training.epochs !== 10) errors.push('epochs must be 10');
    if (training.cosine !== true) errors.push('cosine must be true');
    if (training.warmupRatio !== 0.1) errors.push('warmupRatio must be 0.1');
    if (training.globalBatch !== GLOBAL_BATCH) errors.push(`globalBatch must be ${GLOBAL_BATCH}`);
    if (training.bf16 !== true) errors.push('bf16 must be true');
  }

  const runtime = input.runtime;
  if (!isRecord(runtime)) {
    errors.push('runtime must be an object');
  } else {
    if (runtime.blockSize !== BLOCK_SIZE) errors.push('runtime.blockSize must be 32');
    if (runtime.contextTokens !== CONTEXT_TOKENS) errors.push('runtime.contextTokens must be 512');
    if (
      typeof runtime.maxBytes !== 'number' ||
      !Number.isSafeInteger(runtime.maxBytes) ||
      runtime.maxBytes <= 0 ||
      runtime.maxBytes > ONE_GIB
    ) {
      errors.push('runtime.maxBytes must be a positive integer <= 1 GiB');
    }
  }

  const sizeTarget = input.sizeTarget;
  if (!isRecord(sizeTarget)) {
    errors.push('sizeTarget must be an object');
  } else {
    if (sizeTarget.minBytes !== SIZE_TARGET_MIN || sizeTarget.maxBytes !== SIZE_TARGET_MAX) {
      errors.push('sizeTarget must be 0.35..0.85 GiB');
    }
  }

  const gates = input.gates;
  if (!Array.isArray(gates)) {
    errors.push('gates must be an array');
  } else {
    if (new Set(gates).size !== gates.length) errors.push('gates contains duplicates');
    const missing = GATE_IDS.filter((gate) => !gates.includes(gate));
    if (missing.length > 0) errors.push(`gates missing: ${missing.join(', ')}`);
    const unknown = gates.filter(
      (gate) => typeof gate !== 'string' || !GATE_IDS.includes(gate as (typeof GATE_IDS)[number]),
    );
    if (unknown.length > 0) errors.push(`gates unknown: ${unknown.join(', ')}`);
  }

  return errors.length === 0
    ? { ok: true, value: input as unknown as ModelSpec }
    : { ok: false, errors };
}

export function validateArtifact(input: unknown): ArtifactValidation {
  const errors: string[] = [];
  if (!isRecord(input)) return { ok: false, errors: ['artifact must be an object'] };
  for (const key of unknownKeys(input, ARTIFACT_KEYS)) errors.push(`unknown artifact key: ${key}`);

  if (typeof input.modelId !== 'string' || !ID.test(input.modelId))
    errors.push('modelId is invalid');
  if (typeof input.repo !== 'string' || !HF_REPO.test(input.repo))
    errors.push('repo must be owner/name');
  if (!isHex(input.revision, 40)) errors.push('revision must be 40-hex');
  if (typeof input.file !== 'string' || !FILE.test(input.file))
    errors.push('file must be a plain .gguf name');
  if (!isHex(input.sha256, 64)) errors.push('sha256 must be 64-lowercase-hex');
  if (
    typeof input.maxBytes !== 'number' ||
    !Number.isSafeInteger(input.maxBytes) ||
    input.maxBytes <= 0 ||
    input.maxBytes > ONE_GIB
  ) {
    errors.push('maxBytes must be <= 1 GiB');
  }
  if (typeof input.url === 'string') {
    try {
      const url = new URL(input.url);
      const expected = `/${input.repo}/resolve/${input.revision}/${input.file}`;
      if (
        url.protocol !== 'https:' ||
        url.hostname !== 'huggingface.co' ||
        url.port ||
        url.username ||
        url.password
      )
        errors.push('url must be https://huggingface.co without port or userinfo');
      if (url.pathname !== expected) errors.push('url must be /<repo>/resolve/<rev>/<file>');
      if (url.search || url.hash) errors.push('url must not contain query or fragment');
    } catch {
      errors.push('url must be a valid URL');
    }
  } else {
    errors.push('url must be a string');
  }

  return errors.length === 0
    ? { ok: true, value: input as unknown as PinnedArtifact }
    : { ok: false, errors };
}

export function validatePinned(spec: ModelSpec, artifact: PinnedArtifact): PinValidation {
  const errors: string[] = [];
  if (spec.id !== artifact.modelId) errors.push('artifact.modelId must equal spec.id');
  if (spec.source.repo !== artifact.repo) errors.push('artifact.repo must equal spec.source.repo');
  if (spec.source.revision !== artifact.revision)
    errors.push('artifact.revision must equal spec.source.revision');
  if (artifact.maxBytes > spec.runtime.maxBytes || artifact.maxBytes > ONE_GIB) {
    errors.push('artifact.maxBytes exceeds the runtime budget');
  }
  if (!artifact.file.includes(spec.conversion.quant))
    errors.push('artifact.file must match the quant');
  return errors.length === 0 ? { ok: true } : { ok: false, errors };
}

export function buildCommandPlan(spec: ModelSpec): CommandStep[] {
  const sftOut = `.models/sft/${spec.id}`;
  const ggufOut = `artifacts/${spec.id}-${spec.conversion.quant}.gguf`;
  const steps: Array<Omit<CommandStep, 'command'>> = [
    {
      id: 'convert-ar',
      cwd: '.',
      argv: [
        'python3',
        CONVERT_AR_TOOL,
        '--model_name_or_path',
        spec.source.repo,
        '--revision',
        spec.source.revision,
        '--output_dir',
        `.models/a2d/${spec.id}`,
      ],
      gate: 'C5',
    },
    {
      id: 'sft',
      cwd: '.',
      argv: [
        'accelerate',
        'launch',
        SFT_TOOL,
        '--block_size',
        String(spec.training.blockSize),
        '--max_length',
        String(spec.training.maxLength),
        '--num_train_epochs',
        String(spec.training.epochs),
        '--learning_rate',
        String(spec.training.learningRate),
        '--lr_scheduler_type',
        spec.training.cosine ? 'cosine' : 'linear',
        '--warmup_ratio',
        String(spec.training.warmupRatio),
        '--global_batch_size',
        String(spec.training.globalBatch),
        ...(spec.training.bf16 ? ['--bf16'] : []),
        '--response_only',
        String(spec.training.responseOnly),
        '--loss_weight_type',
        spec.training.lossWeightType,
        '--loss_norm_type',
        spec.training.lossNormType,
        '--loss_weight_formula',
        spec.training.lossWeightFormula,
        '--time_epsilon',
        String(spec.training.timeEpsilon),
        '--right_shift_logits',
        String(spec.training.rightShiftLogits),
        '--append_eos_block',
        String(spec.training.appendEOSBlock),
        '--attention_backend',
        spec.training.attentionBackend,
        '--output_dir',
        sftOut,
      ],
      gate: 'C1,C2,C3,C4,C6,C7',
    },
    {
      id: 'convert-gguf',
      cwd: '.',
      argv: [
        'python3',
        CONVERT_GGUF_TOOL,
        sftOut,
        ggufOut,
        '--quant',
        spec.conversion.quant,
        '--name',
        spec.id,
      ],
      gate: 'G1,G2,G3,G4,G5,G6',
    },
    {
      id: 'pin-verify',
      cwd: '.',
      argv: [
        'node',
        '--experimental-strip-types',
        CHECK_TOOL,
        'model-dev/model.json',
        '--artifact',
        'model-dev/artifact.json',
      ],
      gate: 'G0',
    },
    {
      id: 'verify-contract',
      cwd: '.',
      argv: [
        'node',
        '--experimental-strip-types',
        CHECK_TOOL,
        'model-dev/model.json',
        '--contract',
      ],
      gate: 'T1,T2,T3,T4,T5,T6',
    },
  ];
  return steps.map((step) => ({
    ...step,
    command: step.argv.map((arg) => (/[\s'"`$]/.test(arg) ? JSON.stringify(arg) : arg)).join(' '),
  }));
}
