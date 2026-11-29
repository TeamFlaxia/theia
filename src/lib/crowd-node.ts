/**
 * Theia のページを Crowd ノードとして動かすためのブラウザ側エントリ。
 *
 * バンドルは `@flaxia/node` のビルド済み dist を `/crowd/v<version>-0/` に
 * 配置し、実行時に動的 import する（SvelteKit のバンドルには含めない）。
 * Flaxia 本体と同じ構成・同じピンを使い、同意 UI は SDK 標準のバナーに
 * 任せる。SSR 中は何もしない。
 */

/** 配置済みバンドルのバージョン（vite.config.ts と共有する）。 */
export const CROWD_NODE_VERSION = '0.11.4';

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
  code: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/148a0139aa0370e32fa153d46f68b4e0dcb9da38/theia-code-zero-f32.gguf',
    sha256: '5e8f0bb1b7ff098ec3ae0483599f5aa354b5432e7df7978fb1e329aab8ceaf0f',
    maxBytes: 80767200,
    revision: '148a0139aa0370e32fa153d46f68b4e0dcb9da38',
  },
  math: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/148a0139aa0370e32fa153d46f68b4e0dcb9da38/theia-math-zero-f32.gguf',
    sha256: '85457b47eef61ba66d0b04ad4ee8072753256e370e92773a9f13e1f84ed3e1fc',
    maxBytes: 80767200,
    revision: '148a0139aa0370e32fa153d46f68b4e0dcb9da38',
  },
  chat: {
    url: 'https://huggingface.co/RemydreScarlet/theia-lora-adapters/resolve/148a0139aa0370e32fa153d46f68b4e0dcb9da38/theia-chat-zero-f32.gguf',
    sha256: '7f2066cf98110c77a725e3a4f28506983e260c69c0ba3bd47c22ac97bd2f3529',
    maxBytes: 80767200,
    revision: '148a0139aa0370e32fa153d46f68b4e0dcb9da38',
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
    modulePromise = (
      import(/* @vite-ignore */ crowdNodeEntry(version)) as Promise<FlaxiaNodeModule>
    ).then(async (mod) => {
      await mod.initFlaxiaNodeConsent();
      return mod;
    });
  }
  return modulePromise;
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
  return controller;
}

export function getCrowdNodeController(): CrowdNodeController | null {
  return controller;
}
