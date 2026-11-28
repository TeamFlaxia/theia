/**
 * 開発 / preview ミドルウェアの catch 用。アダプタの HTTP ステータスだけを引き継ぎ、
 * エラー本文（内部ホストやスタック）は絶対にクライアントへ出さない。
 */

export interface ApiFailure {
  status: number;
  body: string;
}

/** 利用可能な HTTP エラーステータスだけを尊重し、それ以外は 500 に落とす。 */
export function apiFailureStatus(error: unknown): number {
  if (error && typeof error === 'object') {
    const status = (error as { status?: unknown }).status;
    if (typeof status === 'number' && Number.isInteger(status) && status >= 400 && status <= 599) {
      return status;
    }
  }
  return 500;
}

export function apiFailure(label: string, error: unknown): ApiFailure {
  return {
    status: apiFailureStatus(error),
    body: JSON.stringify({ error: `${label}_failed` }),
  };
}
