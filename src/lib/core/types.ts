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
  /** 実エンジンに未接続であることの明示など。 */
  notice?: string;
}

export type StreamEvent =
  | { type: 'meta'; meta: SwarmMeta }
  | { type: 'token'; token: string }
  | { type: 'done'; usage?: { steps: number; tokens: number } }
  | { type: 'error'; message: string };
