import { CrowdInference } from '../adapters/crowd/crowd-inference.ts';
import { CrowdUnavailableInference } from '../adapters/crowd/crowd-unavailable.ts';
import { EnsembleInference } from '../adapters/crowd/ensemble-inference.ts';
import { DemoInference } from '../adapters/local/demo-inference.ts';
import type { InferencePort } from '../ports/inference.ts';
import { validateModelId } from './security.ts';
import { createInMemoryTrainingLog, type TrainingLogPort } from './training-log.ts';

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
  THEIA_CROWD_FIRST_EVENT_MS?: string;
  THEIA_ENSEMBLE?: string;
  THEIA_ENSEMBLE_EXPERTS?: string;
  THEIA_ENSEMBLE_SEND_EXPERT?: string;
  THEIA_ENSEMBLE_MAX_ROUNDS?: string;
  THEIA_ENSEMBLE_FIRST_EVENT_MS?: string;
  THEIA_CROWD_SUBSCRIBE?: string;
  /** 1 のときだけコミットログを集める（既定は無効）。 */
  THEIA_TRAINING_LOG?: string;
  /** CLI が JSON を渡す先のオフタイム学習コマンド（未設定なら stdout のみ）。 */
  THEIA_OFFLINE_TRAIN_CMD?: string;
}

export interface TheiaDeps {
  inference: InferencePort;
  requestedMode: 'demo' | 'crowd';
  version: string;
  allowedOrigin?: string;
  /** Crowd を要求したが使えない場合の固定コード（内部情報は含めない）。 */
  degradedReason?: string;
  /** Crowd が実行時に失敗した理由（最新のリクエストが更新する）。 */
  runtimeReason?: string;
  /** THEIA_TRAINING_LOG=1 のときだけ設定される best-effort なログ sink。 */
  trainingLog?: TrainingLogPort;
}

export const THEIA_VERSION = '0.1.0-alpha.2';
export const DEFAULT_MODEL = 'theia-demo-2b';

/** @flaxia/sdk の isTheiaExpertId と同じ形式（小文字英数字とハイフン、最大 51 文字）。 */
const EXPERT_ID = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const MAX_EXPERT_ID_CHARS = 51;

/**
 * 同一プロセスのリクエストをまたいでエントリを溜める既定の sink。
 * Worker 再起動で消えるため、永続化が必要なら外部 store を注入する。
 */
const sharedTrainingLog = createInMemoryTrainingLog();

function parseExperts(value: string | undefined): string[] | undefined {
  if (value === undefined || value.trim() === '') return undefined;
  const experts = value
    .split(',')
    .map((expert) => expert.trim())
    .filter(Boolean);
  if (
    experts.length === 0 ||
    experts.some((expert) => expert.length > MAX_EXPERT_ID_CHARS || !EXPERT_ID.test(expert))
  ) {
    throw new Error('crowd_config_invalid');
  }
  return experts;
}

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
  const trainingLog =
    (env.THEIA_TRAINING_LOG ?? '').trim().toLowerCase() === '1' ? sharedTrainingLog : undefined;
  const base: TheiaDeps = {
    inference: demo,
    requestedMode,
    version: THEIA_VERSION,
    ...(trainingLog ? { trainingLog } : {}),
    allowedOrigin:
      env.THEIA_ALLOWED_ORIGIN === undefined
        ? undefined
        : env.THEIA_ALLOWED_ORIGIN.trim() || 'https://invalid.local',
  };

  if (requestedMode !== 'crowd') return base;

  // crowd が選ばれている限り demo は使わない。設定エラーは error イベントで返す。
  const unavailable = (reason: string): TheiaDeps => ({
    ...base,
    inference: new CrowdUnavailableInference(),
    degradedReason: reason,
  });
  if (!crowdUrl || !crowdKey) return unavailable('crowd_not_configured');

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
    if (
      pollIntervalMs !== undefined &&
      maxPollIntervalMs !== undefined &&
      maxPollIntervalMs < pollIntervalMs
    ) {
      throw new Error('crowd_config_invalid');
    }
    const workload = env.THEIA_CROWD_WORKLOAD?.trim() || 'theia-inference';
    const timeoutMs = parseBounded(env.THEIA_CROWD_TIMEOUT_MS, 1, 3_600_000);
    const firstEventTimeoutMs = parseBounded(env.THEIA_CROWD_FIRST_EVENT_MS, 1, 3_600_000);
    const ensembleFirstEventTimeoutMs = parseBounded(
      env.THEIA_ENSEMBLE_FIRST_EVENT_MS,
      1,
      3_600_000,
    );
    const experts = parseExperts(env.THEIA_ENSEMBLE_EXPERTS);
    // THEIA_MODEL は demo/UI 表示用。Crowd へは明示設定時だけ渡し、
    // 未設定なら CrowdInference 既定の qwen-dlm-4b を使う。
    const crowdModel = validateModelId(configuredModel) ? configuredModel! : undefined;
    const shared = {
      baseUrl: crowdUrl,
      apiKey: crowdKey,
      model: crowdModel,
      workload,
      allowedHosts: hosts,
    };
    const ensemble = (env.THEIA_ENSEMBLE ?? '').trim().toLowerCase() === '1';
    const crowd = ensemble
      ? new EnsembleInference({
          ...shared,
          pollIntervalMs,
          timeoutMs,
          experts,
          sendExpert: (env.THEIA_ENSEMBLE_SEND_EXPERT ?? '').trim().toLowerCase() === '1',
          maxRounds: parseBounded(env.THEIA_ENSEMBLE_MAX_ROUNDS, 1, 128),
          firstEventTimeoutMs: ensembleFirstEventTimeoutMs,
          trainingLog,
        })
      : new CrowdInference({
          ...shared,
          replicas,
          pollIntervalMs,
          maxPollIntervalMs,
          timeoutMs,
          firstEventTimeoutMs,
          subscribe: (env.THEIA_CROWD_SUBSCRIBE ?? '').trim().toLowerCase() === '1',
        });
    return { ...base, inference: crowd };
  } catch {
    return unavailable('crowd_config_invalid');
  }
}
