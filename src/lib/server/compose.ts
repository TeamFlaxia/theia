import { CrowdInference } from '../adapters/crowd/crowd-inference.ts';
import { DemoInference } from '../adapters/local/demo-inference.ts';
import { FallbackInference } from '../adapters/local/fallback-inference.ts';
import type { InferencePort } from '../ports/inference.ts';
import { validateModelId } from './security.ts';

export interface TheiaEnv {
  THEIA_INFERENCE_MODE?: string;
  THEIA_MODEL?: string;
  THEIA_DEMO_DELAY_MS?: string;
  THEIA_ALLOWED_ORIGIN?: string;
  CROWD_ORCHESTRATOR_URL?: string;
  CROWD_API_KEY?: string;
  THEIA_CROWD_WORKLOAD?: string;
  THEIA_CROWD_ALLOWED_HOSTS?: string;
  THEIA_CROWD_REPLICAS?: string;
  THEIA_CROWD_POLL_MS?: string;
  THEIA_CROWD_MAX_POLL_MS?: string;
  THEIA_CROWD_TIMEOUT_MS?: string;
}

export interface TheiaDeps {
  inference: InferencePort;
  /** 設定上どちらを狙っているか（実際に fallback した場合は meta を見る）。 */
  requestedMode: 'demo' | 'crowd';
  version: string;
  /** 設定されていれば、この Origin 以外には CORS ヘッダを返さない。 */
  allowedOrigin?: string;
}

export const THEIA_VERSION = '0.1.0';

function parseDelay(value: string | undefined): number | undefined {
  if (!value) return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : undefined;
}

function parsePositive(value: string | undefined): number | undefined {
  if (!value) return undefined;
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : undefined;
}

/** 実行環境（Cloudflare / Node / Vite dev）に依存しない composition root。 */
export function createDeps(env: TheiaEnv): TheiaDeps {
  const model = validateModelId(env.THEIA_MODEL?.trim()) ? env.THEIA_MODEL!.trim() : 'theia-demo-2b';
  const demo = new DemoInference({
    model,
    tokenDelayMs: parseDelay(env.THEIA_DEMO_DELAY_MS),
  });

  const requestedMode =
    (env.THEIA_INFERENCE_MODE ?? 'demo').toLowerCase() === 'crowd' ? 'crowd' : 'demo';
  const crowdUrl = env.CROWD_ORCHESTRATOR_URL?.trim();
  const crowdKey = env.CROWD_API_KEY?.trim();
  const allowedOrigin = env.THEIA_ALLOWED_ORIGIN?.trim() || undefined;
  const base: TheiaDeps = {
    inference: demo,
    requestedMode,
    version: THEIA_VERSION,
    allowedOrigin,
  };

  if (requestedMode !== 'crowd' || !crowdUrl || !crowdKey) return base;

  const hosts = env.THEIA_CROWD_ALLOWED_HOSTS?.split(',')
    .map((host) => host.trim())
    .filter(Boolean);
  const crowdModel = env.THEIA_MODEL?.trim();
  try {
    const crowd = new CrowdInference({
      baseUrl: crowdUrl,
      apiKey: crowdKey,
      model: validateModelId(crowdModel) ? crowdModel! : 'qwen-dlm-4b',
      workload: env.THEIA_CROWD_WORKLOAD?.trim() || 'theia-inference',
      allowedHosts: hosts && hosts.length > 0 ? hosts : undefined,
      replicas: parsePositive(env.THEIA_CROWD_REPLICAS),
      pollIntervalMs: parsePositive(env.THEIA_CROWD_POLL_MS),
      maxPollIntervalMs: parsePositive(env.THEIA_CROWD_MAX_POLL_MS),
      timeoutMs: parsePositive(env.THEIA_CROWD_TIMEOUT_MS),
    });
    return { ...base, inference: new FallbackInference(crowd, demo) };
  } catch {
    // 設定ミスでプロセスを落とさず、demo に退避する（health は degraded を示す）。
    return base;
  }
}
