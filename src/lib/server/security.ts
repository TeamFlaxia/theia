/** 入力検証とエラー開示を一元化する純関数。実行環境依存は持たない。 */

const MODEL_ID = /^[A-Za-z0-9][A-Za-z0-9._:-]*$/;
const TASK_ID = /^[A-Za-z0-9_-]+$/;
export const MAX_MODEL_ID_CHARS = 128;
export const MAX_STEPS = 256;

/**
 * Crowd orchestrator の URL を検証して正規化する。
 * https 必須・userinfo 禁止・パス/クエリ/フラグメント禁止・非標準ポート禁止。
 */
export function validateBaseUrl(raw: string, allowedHosts?: readonly string[]): string {
  if (typeof raw !== 'string') throw new Error('invalid_crowd_url');
  const trimmed = raw.trim();
  if (trimmed.includes('?') || trimmed.includes('#')) throw new Error('invalid_crowd_url');
  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    throw new Error('invalid_crowd_url');
  }
  if (url.protocol !== 'https:') throw new Error('invalid_crowd_url');
  if (url.username || url.password) throw new Error('invalid_crowd_url');
  if (url.search || url.hash) throw new Error('invalid_crowd_url');
  if (url.port && url.port !== '443') throw new Error('invalid_crowd_url');

  const path = url.pathname.replace(/\/+$/, '');
  if (path !== '' && path !== '/crowd') throw new Error('invalid_crowd_url');
  if (allowedHosts && !allowedHosts.includes(url.hostname)) throw new Error('invalid_crowd_url');
  return `https://${url.hostname}`;
}

export function clampMaxSteps(value: unknown): number | undefined {
  if (typeof value !== 'number' || !Number.isFinite(value)) return undefined;
  const clamped = Math.floor(value);
  return clamped >= 1 ? Math.min(clamped, MAX_STEPS) : undefined;
}

export function validateModelId(value: unknown): boolean {
  return (
    typeof value === 'string' &&
    value.length >= 1 &&
    value.length <= MAX_MODEL_ID_CHARS &&
    MODEL_ID.test(value)
  );
}

export function isSafeTaskId(value: unknown): value is string {
  return (
    typeof value === 'string' && value.length >= 1 && value.length <= 128 && TASK_ID.test(value)
  );
}

/** クライアントへ返すエラーは固定コードのみ。内部 URL / stack / 上流本文は出さない。 */
const ERROR_CODES = ['crowd_unavailable', 'internal_error'] as const;

export function sanitizeError(error: unknown, mode?: 'demo' | 'crowd'): string {
  try {
    if (error && typeof error === 'object' && 'code' in error) {
      const code = (error as { code?: unknown }).code;
      if (typeof code === 'string' && ERROR_CODES.includes(code as (typeof ERROR_CODES)[number])) {
        return code;
      }
    }
  } catch {
    return 'internal_error';
  }
  let name: unknown;
  try {
    name = error && typeof error === 'object' ? (error as { name?: unknown }).name : undefined;
  } catch {
    return 'internal_error';
  }
  if (name === 'CrowdUnavailableError') return 'crowd_unavailable';
  if (name === 'Error' && mode !== 'demo') return 'crowd_unavailable';
  return 'internal_error';
}

export function isAllowedOrigin(origin: string | undefined, allowed: string | undefined): boolean {
  if (!allowed) return true;
  return origin === allowed;
}

/**
 * Origin 検証。不一致 Origin は全メソッド拒否、Origin なしの安全なメソッドのみ許可。
 * 同一オリジンの GET / HEAD と監視・ヘルスチェックは Origin を送らない。
 */
export function isRequestOriginAllowed(
  origin: string | undefined,
  method: string,
  allowedOrigin?: string,
): boolean {
  if (!allowedOrigin) return true;
  if (method === 'OPTIONS' || origin === allowedOrigin) return true;
  return origin === undefined && (method === 'GET' || method === 'HEAD');
}

export function corsHeaders(
  origin: string | undefined,
  allowedOrigin?: string,
): Record<string, string> {
  const headers: Record<string, string> = {
    'access-control-allow-methods': 'GET, POST, OPTIONS',
    'access-control-allow-headers': 'content-type, accept',
    'access-control-max-age': '86400',
    vary: 'Origin',
  };
  if (!allowedOrigin) {
    headers['access-control-allow-origin'] = '*';
  } else if (isAllowedOrigin(origin, allowedOrigin)) {
    headers['access-control-allow-origin'] = allowedOrigin;
  }
  return headers;
}
