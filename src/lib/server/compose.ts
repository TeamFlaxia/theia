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
  requestedMode: 'demo' | 'crowd';
  version: string;
  allowedOrigin?: string;
  /** Crowd を要求したが使えない場合の固定コード（内部情報は含めない）。 */
  degradedReason?: string;
}

export const THEIA_VERSION = '0.1.0';
export const DEFAULT_MODEL = 'theia-demo-2b';

function parseDelay(value: string | undefined): number | undefined {
  if (!value) return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : undefined;
}

/** 設定された値が範囲外なら設定エラーとして扱う（黙ってクランプしない）。 */
function parseBounded(value: string | undefined, min: number, max: number): number | undefined {
  if (value === undefined || value.trim() === '') return undefined;
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < min || parsed > max) {
    throw new Error('crowd_config_invalid');
  }
  return parsed;
}

/** 実行環境（Cloudflare / Node / Vite dev）に依存しない composition root。 */
export function createDeps(env: TheiaEnv): TheiaDeps {
  const configuredModel = env.THEIA_MODEL?.trim();
  const model = validateModelId(configuredModel) ? configuredModel! : DEFAULT_MODEL;
  const demo = new DemoInference({ model, tokenDelayMs: parseDelay(env.THEIA_DEMO_DELAY_MS) });

  const requestedMode =
    (env.THEIA_INFERENCE_MODE ?? 'demo').trim().toLowerCase() === 'crowd' ? 'crowd' : 'demo';
  const crowdUrl = env.CROWD_ORCHESTRATOR_URL?.trim();
  const crowdKey = env.CROWD_API_KEY?.trim();
  const base: TheiaDeps = {
    inference: demo,
    requestedMode,
    version: THEIA_VERSION,
    allowedOrigin: env.THEIA_ALLOWED_ORIGIN?.trim() || undefined,
  };

  if (requestedMode !== 'crowd') return base;
  if (!crowdUrl || !crowdKey) return { ...base, degradedReason: 'crowd_not_configured' };

  try {
    const hostsRaw = env.THEIA_CROWD_ALLOWED_HOSTS;
    const hosts =
      hostsRaw === undefined
        ? undefined
        : hostsRaw
            .split(',')
            .map((host) => host.trim().toLowerCase())
            .filter(Boolean);
    const replicas = parseBounded(env.THEIA_CROWD_REPLICAS, 1, 4);
    const pollIntervalMs = parseBounded(env.THEIA_CROWD_POLL_MS, 1, 60_000);
    const maxPollIntervalMs = parseBounded(env.THEIA_CROWD_MAX_POLL_MS, 1, 60_000);
    if (pollIntervalMs !== undefined && maxPollIntervalMs !== undefined && maxPollIntervalMs < pollIntervalMs) {
      throw new Error('crowd_config_invalid');
    }
    const crowd = new CrowdInference({
      baseUrl: crowdUrl,
      apiKey: crowdKey,
      model,
      workload: env.THEIA_CROWD_WORKLOAD?.trim() || 'theia-inference',
      allowedHosts: hosts,
      replicas,
      pollIntervalMs,
      maxPollIntervalMs,
      timeoutMs: parseBounded(env.THEIA_CROWD_TIMEOUT_MS, 1, 3_600_000),
    });
    return { ...base, inference: new FallbackInference(crowd, demo) };
  } catch {
    return { ...base, degradedReason: 'crowd_config_invalid' };
  }
}
