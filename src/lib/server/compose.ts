import { CrowdInference } from '../adapters/crowd/crowd-inference.ts';
import { DemoInference } from '../adapters/local/demo-inference.ts';
import { FallbackInference } from '../adapters/local/fallback-inference.ts';
import type { InferencePort } from '../ports/inference.ts';

export interface TheiaEnv {
  THEIA_INFERENCE_MODE?: string;
  THEIA_MODEL?: string;
  THEIA_DEMO_DELAY_MS?: string;
  CROWD_ORCHESTRATOR_URL?: string;
  CROWD_API_KEY?: string;
  THEIA_CROWD_WORKLOAD?: string;
}

export interface TheiaDeps {
  inference: InferencePort;
  /** 設定上どちらを狙っているか（実際に fallback した場合は meta を見る）。 */
  requestedMode: 'demo' | 'crowd';
  version: string;
}

export const THEIA_VERSION = '0.1.0';

function parseDelay(value: string | undefined): number | undefined {
  if (!value) return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : undefined;
}

/**
 * 実行環境（Cloudflare / Node / Vite dev）に依存しない composition root。
 * 環境変数の読み取りだけを行い、アダプタを組み立てる。
 */
export function createDeps(env: TheiaEnv): TheiaDeps {
  const model = env.THEIA_MODEL?.trim() || 'theia-demo-2b';
  const demo = new DemoInference({
    model,
    tokenDelayMs: parseDelay(env.THEIA_DEMO_DELAY_MS),
  });

  const requestedMode =
    (env.THEIA_INFERENCE_MODE ?? 'demo').toLowerCase() === 'crowd' ? 'crowd' : 'demo';
  const crowdUrl = env.CROWD_ORCHESTRATOR_URL?.trim();
  const crowdKey = env.CROWD_API_KEY?.trim();

  if (requestedMode === 'crowd' && crowdUrl && crowdKey) {
    const crowd = new CrowdInference({
      baseUrl: crowdUrl,
      apiKey: crowdKey,
      model: env.THEIA_MODEL?.trim() || 'qwen-dlm-4b',
      workload: env.THEIA_CROWD_WORKLOAD?.trim() || 'theia-inference',
    });
    return { inference: new FallbackInference(crowd, demo), requestedMode, version: THEIA_VERSION };
  }

  return { inference: demo, requestedMode, version: THEIA_VERSION };
}
