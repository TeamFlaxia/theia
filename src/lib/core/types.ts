/**
 * Theia のプラットフォーム非依存な型。
 *
 * このファイル（および core/ 全体）は Cloudflare / Node / ブラウザのどれにも
 * 依存しない。アダプタ層だけが実行環境を知る。
 */

export type Role = 'system' | 'user' | 'assistant';

export interface ChatMessage {
  id?: string;
  role: Role;
  content: string;
  createdAt?: number;
}

export interface ChatRequest {
  messages: ChatMessage[];
  model?: string;
  conversationId?: string;
  /** 1 応答あたりの最大ステップ数（デモ/実エンジン共通のヒント）。 */
  maxSteps?: number;
}

export type SwarmNodeStatus = 'idle' | 'denoising' | 'committed' | 'dropped';

export interface SwarmNode {
  id: string;
  label: string;
  region?: string;
  /** マージ時の相対的な寄与（0..1）。 */
  weight: number;
  /** 直近 step の予測 confidence（0..1）。 */
  confidence: number;
  status: SwarmNodeStatus;
  latencyMs: number;
}

export interface MergeStep {
  step: number;
  totalSteps: number;
  committed: number;
  masked: number;
  confidence: number;
  activeNodes: number;
}

export type MergeRule = 'confidence-count' | 'logit-mean' | 'probability-mean' | 'poe';

export interface SwarmMeta {
  engine: 'demo' | 'crowd';
  model: string;
  /** Self-Repulsion の path 数 K。 */
  paths: number;
  nodes: SwarmNode[];
  merge: {
    rule: MergeRule;
    temperature: number;
    /** Self-Repulsion の strength λ。 */
    strength: number;
    steps: MergeStep[];
  };
  /** Host reducer の直近ラウンド統計（ensemble のみ）。 */
  stats?: {
    received: number;
    applied: number;
    committed: number;
    agreement: number;
    usedRounds: number;
    /** Present only when a commit used the last-resort 'fallback-best' path. */
    commitReason?: string;
    /** Dispatched tasks whose poll failed this round (present when > 0). */
    pollFailures?: number;
  };
  /** 実エンジンに未接続であることの明示など。 */
  notice?: string;
}

// --- Delta canvas (distributed ensemble) ---
//
// Mirrors the `theia-inference` types in `@flaxia/sdk` (`packages/sdk/src/types.ts`).
// Theia keeps its own copy because the chat service is vendor-neutral and does
// not import the SDK at runtime; keep the two definitions in sync.
//
// Theia's canvas is text plus a set of span slots. Each expert proposes
// `replace` edits for open spans together with a confidence; the host
// accumulates those proposals as evidence and commits them with a deterministic
// projection. Keeping the canvas in text space (rather than token ids) is what
// lets same-tokenizer LoRA experts merge today and byte-level experts later.

export interface TheiaSpan {
  id: string;
  /** UTF-16 offsets, `[start, end)` into `TheiaCanvas.text`. */
  start: number;
  end: number;
}

/** A span in a canvas snapshot, including whether it is still open. */
export interface TheiaCanvasSpan extends TheiaSpan {
  open: boolean;
}

export interface TheiaCanvas {
  version: number;
  text: string;
  /**
   * Every span slot. Open slots are unmasked positions; committed slots may
   * still be revised when the host enables revisions.
   */
  spans: TheiaCanvasSpan[];
}

export type TheiaEditOp = {
  kind: 'replace';
  /** Must exactly match an editable span of the canvas snapshot. */
  span: [number, number];
  text: string;
  /** Optional per-token probabilities used to calibrate confidence. */
  tokenProbs?: number[];
};

export interface TheiaDelta {
  /** Idempotency key; re-delivery of the same id is ignored. */
  id: string;
  expert: string;
  /** Canvas version this proposal was computed from. */
  baseVersion: number;
  round: number;
  ops: TheiaEditOp[];
  /** Self-reported confidence in `[0, 1]`. */
  confidence: number;
  entropy?: number;
  ageRounds?: number;
}

export type StreamEvent =
  | { type: 'meta'; meta: SwarmMeta }
  | {
      type: 'token';
      token: string;
      /**
       * Full text to display after this chunk. When present the client must set
       * (not append) the message content: a span `replace` revision supersedes
       * earlier text instead of concatenating with it.
       */
      snapshot?: string;
    }
  | { type: 'done'; usage?: { steps: number; tokens: number } }
  | { type: 'error'; message: string };
