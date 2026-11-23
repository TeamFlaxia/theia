/**
 * Demo engine の純ロジック。
 *
 * 本物の拡散言語モデルが接続されるまでの間、Theia の UI・ストリーミング・
 * swarm 可視化を確認するための決定論的な応答生成。外部 I/O を持たないので
 * ブラウザでも Node でもテストできる。
 */

import type { ChatMessage, MergeStep, SwarmMeta, SwarmNode } from './types.ts';

const DEMO_NOTICE = 'Demo engine — Crowd の dLLM ノードにはまだ接続していません。';

interface DemoVariant {
  title: string;
  body: string[];
}

function truncate(value: string, max = 140): string {
  const trimmed = value.trim().replace(/\s+/g, ' ');
  return trimmed.length > max ? `${trimmed.slice(0, max)}…` : trimmed;
}

function hasJapanese(value: string): boolean {
  return /[\u3040-\u30ff\u3400-\u9fff]/.test(value);
}

function lastUserMessage(messages: ChatMessage[]): string {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].role === 'user') return messages[i].content;
  }
  return '';
}

function pickVariant(prompt: string): DemoVariant {
  const lower = prompt.toLowerCase();

  if (!prompt.trim()) {
    return {
      title: 'Theia へようこそ',
      body: [
        'Theia は、Flaxia Crowd の分散ノードで小さな拡散言語モデル（dLLM）を走らせ、そのトークン分布を非同期に重ね合わせるチャットサービスです。',
        '',
        'いまは UI とオーケストレーションを確認するためのデモモードです。Crowd の dLLM ノードが接続されると、同じインターフェースのまま実推論に切り替わります。',
      ],
    };
  }

  if (/crowd|クラウド|分散|swarm|スウォーム/.test(lower)) {
    return {
      title: 'Flaxia Crowd と Theia',
      body: [
        'Flaxia Crowd は、一般ウェブサイトの訪問者ブラウザをノードとして活用する分散処理基盤です。Theia はその上で dLLM の denoising を分散実行します。',
        '',
        '### 重ね合わせの流れ',
        '1. 各ノードが同じ prompt に対して denoise step を実行する',
        '2. ノードごとに `[MASK]` 位置のトークン分布（logits）が返る',
        '3. confidence と鮮度で重み付けして分布をマージする',
        '4. Self-Repulsion で path の重複を抑え、coverage を上げる',
        '5. 確定したトークンを次の step の canvas に反映する',
        '',
        '右側の Swarm パネルに、参加ノード・step 進捗・マージ規則が表示されます。',
      ],
    };
  }

  if (/code|コード|python|typescript|実装/.test(lower)) {
    return {
      title: '実装のヒント',
      body: [
        'Theia の推論は `InferencePort` で抽象化されています。デモ実装と Crowd 実装を差し替えても、UI と HTTP ハンドラは変更不要です。',
        '',
        '```ts',
        'export interface InferencePort {',
        "  readonly mode: 'demo' | 'crowd';",
        '  readonly model: string;',
        '  stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent>;',
        '}',
        '```',
        '',
        'マージ規則は `src/lib/core/merge.ts` に純関数として実装しています。',
      ],
    };
  }

  if (/自己紹介|who are you|what is theia|theiaとは|theia とは/.test(lower)) {
    return {
      title: 'Theia について',
      body: [
        'Theia は、Flaxia Crowd の性能を見せるための AI チャットサービスです。',
        '',
        '- 小さな拡散言語モデルを複数ノードで非同期に実行する',
        '- トークン分布を confidence 重み付きでマージする',
        '- Self-Repulsion で path の多様性を保つ',
        '- 参加ノードと denoise の過程を可視化する',
        '',
        '名前はギリシャ神話のティターン、テイアーに由来します。',
      ],
    };
  }

  return {
    title: 'デモ応答',
    body: [
      `「${truncate(prompt)}」について、Theia のデモエンジンが応答しています。`,
      '',
      'これは本物の拡散言語モデルではなく、チャット UI・ストリーミング・分散マージの可視化を確認するためのデモ応答です。Crowd の dLLM ノードが接続されると、同じ `InferencePort` のまま実推論に切り替わります。',
      '',
      '### いま確認できること',
      '- SSE によるトークンストリーミング',
      '- ノードごとの confidence とマージ規則の表示',
      '- Self-Repulsion の count penalty を含む分布マージ',
      '- 会話履歴のローカル永続化',
    ],
  };
}

function renderEnglish(prompt: string): string[] {
  return [
    `Theia's demo engine is responding to: “${truncate(prompt)}”.`,
    '',
    'This is not a real diffusion language model yet. It exists to exercise the chat UI, token streaming, and the swarm merge visualization. When Flaxia Crowd dLLM nodes are connected, the same `InferencePort` switches to real inference.',
    '',
    '### What you can inspect',
    '- Server-sent token streaming',
    '- Per-node confidence and the merge rule',
    '- Distribution merging with a Self-Repulsion count penalty',
    '- Conversation history persisted locally',
  ];
}

export function composeReply(messages: ChatMessage[]): string {
  const prompt = lastUserMessage(messages);
  const isAscii = [...prompt].every((char) => (char.codePointAt(0) ?? 0) < 128);
  if (prompt.trim() && !hasJapanese(prompt) && isAscii) {
    const variant = pickVariant(prompt);
    return [variant.title, '', ...renderEnglish(prompt)].join('\n');
  }
  const variant = pickVariant(prompt);
  return [variant.title, '', ...variant.body].join('\n');
}

const NODE_SEEDS: Array<Pick<SwarmNode, 'label' | 'region'>> = [
  { label: 'tokyo-01', region: 'JP' },
  { label: 'osaka-02', region: 'JP' },
  { label: 'seoul-01', region: 'KR' },
  { label: 'frankfurt-03', region: 'DE' },
  { label: 'oregon-02', region: 'US' },
  { label: 'sydney-01', region: 'AU' },
];

function buildNodes(paths: number): SwarmNode[] {
  const count = Math.max(1, Math.min(paths, NODE_SEEDS.length));
  return Array.from({ length: count }, (_, index) => {
    const seed = NODE_SEEDS[index];
    const confidence = 0.62 + ((index * 37) % 29) / 100;
    return {
      id: `node-${index + 1}`,
      label: seed.label,
      region: seed.region,
      weight: Number((confidence / count).toFixed(3)),
      confidence: Number(confidence.toFixed(2)),
      status: 'idle',
      latencyMs: 38 + ((index * 53) % 120),
    };
  });
}

function buildSteps(totalSteps: number, paths: number): MergeStep[] {
  const sampleCount = 12;
  return Array.from({ length: sampleCount }, (_, index) => {
    const ratio = (index + 1) / sampleCount;
    const committed = Math.round(32 * ratio);
    return {
      step: Math.round(totalSteps * ratio),
      totalSteps,
      committed,
      masked: Math.max(32 - committed, 0),
      confidence: Number((0.48 + 0.46 * ratio).toFixed(2)),
      activeNodes: Math.max(1, Math.round(paths * (0.72 + 0.28 * ratio))),
    };
  });
}

export interface SwarmMetaOptions {
  model?: string;
  paths?: number;
  totalSteps?: number;
  rule?: SwarmMeta['merge']['rule'];
  temperature?: number;
  strength?: number;
}

export function buildSwarmMeta(options: SwarmMetaOptions = {}): SwarmMeta {
  const paths = Math.max(1, options.paths ?? NODE_SEEDS.length);
  const totalSteps = Math.max(8, options.totalSteps ?? 128);
  return {
    engine: 'demo',
    model: options.model ?? 'theia-demo-2b',
    paths,
    nodes: buildNodes(paths),
    merge: {
      rule: options.rule ?? 'confidence-count',
      temperature: options.temperature ?? 0.6,
      strength: options.strength ?? 64,
      steps: buildSteps(totalSteps, paths),
    },
    notice: DEMO_NOTICE,
  };
}

/** 進捗（0..1）に合わせて denoise の見た目を更新する。 */
export function progressMeta(meta: SwarmMeta, ratio: number): SwarmMeta {
  const clamped = Math.min(Math.max(ratio, 0), 1);
  const steps = buildSteps(meta.merge.steps.at(-1)?.totalSteps ?? 128, meta.paths);
  const visible = Math.max(1, Math.ceil(steps.length * clamped));
  const active = steps[visible - 1];
  return {
    ...meta,
    nodes: meta.nodes.map((node, index) => {
      const threshold = (index + 1) / (meta.nodes.length + 1);
      return {
        ...node,
        status: visible >= steps.length ? 'committed' : threshold <= clamped ? 'denoising' : 'idle',
        confidence: Math.min(0.99, node.confidence + 0.22 * clamped),
      };
    }),
    merge: {
      ...meta.merge,
      steps: steps.slice(0, visible),
      // expose the latest sampled step through the last entry
      ...(active ? {} : {}),
    },
  };
}

/**
 * テキストをストリーミング用のチャンクに分割する。
 * 日本語は文字単位になりすぎないよう 2〜4 文字、英語は単語＋空白を保つ。
 */
export function chunkText(text: string): string[] {
  const chunks: string[] = [];
  let buffer = '';
  const flush = () => {
    if (buffer) {
      chunks.push(buffer);
      buffer = '';
    }
  };

  for (const char of text) {
    if (char === '\n') {
      buffer += char;
      flush();
      continue;
    }
    buffer += char;
    if (/[\s、。，．!?！？]/.test(char)) {
      flush();
    } else if (buffer.length >= 4) {
      flush();
    }
  }
  flush();
  return chunks;
}
