/** 低レイテンシ・ポーリングの純粋な計算部分。副作用のある待機は withTimeout だけ。 */

/** 最初は 25ms から始めて指数バックオフし、上限で打ち切る。 */
export function nextPollDelay(attempt: number, baseMs: number, maxMs: number): number {
  const base = Number.isFinite(baseMs) && baseMs > 0 ? Math.ceil(baseMs) : 1;
  const max = Number.isFinite(maxMs) && maxMs > 0 ? Math.ceil(maxMs) : 1;
  const exponent = Number.isFinite(attempt) && attempt > 0 ? Math.min(Math.floor(attempt), 32) : 0;
  return Math.min(max, base * 2 ** exponent);
}

/** 複数の AbortSignal を 1 つに合成する（AbortSignal.any 非対応ランタイムでも動く）。 */
export function combineSignals(...signals: AbortSignal[]): {
  signal: AbortSignal;
  clear: () => void;
} {
  const controller = new AbortController();
  const listeners: Array<() => void> = [];
  for (const source of signals) {
    if (source.aborted) {
      controller.abort();
      break;
    }
    const onAbort = () => controller.abort();
    source.addEventListener('abort', onAbort, { once: true });
    listeners.push(() => source.removeEventListener('abort', onAbort));
  }
  return {
    signal: controller.signal,
    clear() {
      for (const remove of listeners) remove();
    },
  };
}

/** 親の abort を尊重しつつ、個々の fetch に期限を付ける。 */
export function withTimeout(
  parent: AbortSignal,
  ms: number,
): { signal: AbortSignal; clear: () => void } {
  const controller = new AbortController();
  const onParentAbort = () => controller.abort();
  if (parent.aborted) controller.abort();
  else parent.addEventListener('abort', onParentAbort, { once: true });

  const timer = setTimeout(() => controller.abort(), Number.isFinite(ms) && ms > 0 ? ms : 0);
  return {
    signal: controller.signal,
    clear() {
      clearTimeout(timer);
      parent.removeEventListener('abort', onParentAbort);
    },
  };
}
