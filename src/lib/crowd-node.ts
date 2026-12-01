/**
 * Theia のページを Crowd ノードとして動かすためのブラウザ側エントリ。
 *
 * バンドルは `@flaxia/node` のビルド済み dist を `/crowd/v<version>-0/` に
 * 配置し、実行時に動的 import する（SvelteKit のバンドルには含めない）。
 * Flaxia 本体と同じ構成・同じピンを使い、同意 UI は SDK 標準のバナーに
 * 任せる。SSR 中は何もしない。
 */

/** 配置済みバンドルのバージョン（vite.config.ts と共有する）。 */
export const CROWD_NODE_VERSION = '0.11.15';

/** ノードが接続するオーケストレーター。 */
export const CROWD_ORCHESTRATOR_URL = 'https://crowd.flaxia.app';

/** オーケストレーターに登録するサイト ID。 */
export const CROWD_SITE_ID = 'theia';

/** このサイトが提供するワークロード。 */
export const CROWD_SITE_CAPABILITIES = ['theia-inference'];

interface TheiaAdapterPin {
  url: string;
  sha256: string;
  maxBytes: number;
  revision?: string;
}

/**
 * `model-dev/adapters.json` の実 pin。ブラウザから `process.env` は読めない
 * ため、`@flaxia/node` には `theiaAdapterPins` として渡す。
 */
export const CROWD_THEIA_ADAPTER_PINS: Record<string, TheiaAdapterPin> = {
  e0: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e0-zero-f32.gguf',
    sha256: '1e39d820cd7a31632792eb39e299ed086d76a1d7d3c82d9b68376ddb65d310ba',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
  e1: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e1-zero-f32.gguf',
    sha256: '14e0b274b796d2b8d3174bb40cd892992baa24dd55c69707e0024096828c90f3',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
  e2: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e2-zero-f32.gguf',
    sha256: '33415d6880f8fa92db515bd7c899137f2786e237eabaca5436804e0b7562d776',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
  e3: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e3-zero-f32.gguf',
    sha256: 'fd1b849f70ac965434c3651146e4455e353255ec7beec0757ec073bfb7c89cf7',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
  e4: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e4-zero-f32.gguf',
    sha256: 'c494940c63877cbe4c794c29d7ef578b234ca9af14f7ed66f010db4308c32abc',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
  e5: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e5-zero-f32.gguf',
    sha256: 'b8fab9c20cef91c9555f4f2625d36708e4bfd3b5e9a2dbdb194d1f52d91e9e92',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
  e6: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e6-zero-f32.gguf',
    sha256: '4d36a4ba3d5866fd70c5ce15300ad7eaa4e0b223e855bb318d105db360a1f323',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
  e7: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/0573fcc9a8a6820201184983cb65aeee530e0440/theia-e7-zero-f32.gguf',
    sha256: '671d26fdec21d120ffe01907752474a93b10dac97c9a1cb96ff9ac71c959906c',
    maxBytes: 80767200,
    revision: '0573fcc9a8a6820201184983cb65aeee530e0440',
  },
};

export type CrowdConsentState = 'unset' | 'granted' | 'denied';

export interface CrowdNodeConfig {
  orchestratorUrl: string;
  siteId: string;
  consent: {
    brandName: string;
    position: 'bottom-right' | 'bottom-left' | 'top-right' | 'top-left';
  };
  capabilities: string[];
  theiaAdapterPins: Record<string, TheiaAdapterPin>;
}

export interface CrowdNodeController {
  start(): void;
  stop(): void;
  isRunning(): boolean;
  getConsentState(): CrowdConsentState;
  /** 同意済みノードのワーカーに Theia ベースモデルを先読みさせる。 */
  preloadAiModel(request: { task: 'theia-inference' }): Promise<void>;
}

/** バージョン付きバンドルの最小限の型（SDK 型への依存を避ける）。 */
export interface FlaxiaNodeModule {
  initFlaxiaNode(config: CrowdNodeConfig): CrowdNodeController;
  getFlaxiaNodeConsentState(): CrowdConsentState;
  initFlaxiaNodeConsent(): Promise<CrowdConsentState>;
}

/** イミュータブルにキャッシュされる versioned エントリ。 */
export function crowdNodeEntry(version: string = CROWD_NODE_VERSION): string {
  return `/crowd/v${version}-0/index.js`;
}

let modulePromise: Promise<FlaxiaNodeModule> | null = null;
let controller: CrowdNodeController | null = null;

/**
 * ピン留めされたバンドルを一度だけ読み込む。v0.5.0 以降は保存済みの
 * HMAC 付き同意レコードを検証するまで fail closed なので、初期化前に
 * `initFlaxiaNodeConsent()` を待つ（Flaxia 本体と同じ順番）。
 *
 * `setFlaxiaNodeHostManagedConsent(true)` は呼ばない。Theia は独自の同意
 * UI を持たず、SDK 標準のバナーのクリックを唯一の同意情報源にするため。
 */
export function loadCrowdNodeModule(
  version: string = CROWD_NODE_VERSION,
): Promise<FlaxiaNodeModule> {
  if (!modulePromise) {
    // Internal-test alpha: the versioned bundle path is immutable in Pages,
    // so append a cache-buster to pick up the postbuild auto-preload patch
    // even in browsers that already cached /crowd/v<version>-0/index.js.
    modulePromise = (
      import(
        /* @vite-ignore */ `${crowdNodeEntry(version)}?theia-alpha-no-auto-preload`
      ) as Promise<FlaxiaNodeModule>
    ).then(async (mod) => {
      await mod.initFlaxiaNodeConsent();
      return mod;
    });
  }
  return modulePromise;
}

/** 同意バナーの結果を待つ間隔と、先読みを諦めるまでの上限。 */
const CONSENT_WAIT_MS = 500;
const CONSENT_WAIT_DEADLINE_MS = 10 * 60 * 1000;

/**
 * 同意が確定し、ノードが起動したら Theia のベースモデル（約 342MB）を
 * ワーカーに先読みしておく。チャットの ensemble 要求が届いてから読み込むと
 * 8 ノードすべてが 50〜59 秒のコールドロードで待たされるため。
 *
 * SDK の PLaMO 自動 ai-preload は有効にしない（postbuild で無効化済み）。
 * ここでは `theia-inference` のベースだけを対象にする。
 */
async function warmTheiaBaseModel(node: CrowdNodeController): Promise<void> {
  if (typeof node.preloadAiModel !== 'function') return;
  const deadline = Date.now() + CONSENT_WAIT_DEADLINE_MS;
  while (node.getConsentState() !== 'granted' || !node.isRunning()) {
    if (node.getConsentState() === 'denied' || Date.now() >= deadline) return;
    await new Promise<void>((resolve) => setTimeout(resolve, CONSENT_WAIT_MS));
  }
  try {
    await node.preloadAiModel({ task: 'theia-inference' });
  } catch {
    // 先読みは最適化なので、失敗しても実要求時のオンデマンド読み込みに任せる。
  }
}

/**
 * ブラウザだけでノードを初期化する。同意が未決定なら SDK がバナーを
 * 表示し、訪問者が「同意して開始」を押した時点でノードが起動する。
 * 拒否された場合は起動しない。チャット UI からは独立している。
 */
export async function initCrowdNode(): Promise<CrowdNodeController | null> {
  if (typeof window === 'undefined') return null;
  if (controller) return controller;
  const { initFlaxiaNode } = await loadCrowdNodeModule();
  const result = initFlaxiaNode({
    orchestratorUrl: CROWD_ORCHESTRATOR_URL,
    siteId: CROWD_SITE_ID,
    consent: {
      brandName: 'Theia',
      position: 'bottom-right',
    },
    capabilities: CROWD_SITE_CAPABILITIES,
    theiaAdapterPins: CROWD_THEIA_ADAPTER_PINS,
  });
  controller = result && typeof result.getConsentState === 'function' ? result : null;
  if (controller) void warmTheiaBaseModel(controller);
  return controller;
}

export function getCrowdNodeController(): CrowdNodeController | null {
  return controller;
}
