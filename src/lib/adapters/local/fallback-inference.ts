import { sanitizeError } from '../../server/security.ts';
import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';

/**
 * 本命の推論を試し、最初のイベントを返す前に失敗したらデモへ切り替える。
 *
 * 実際に使ったエンジンを `mode` に反映する（health / UI が実態を表示できるように）。
 * 切り替えた事実は meta.notice に出すが、内部エラー原文は一切クライアントへ出さない。
 */
export class FallbackInference implements InferencePort {
  private currentMode: 'demo' | 'crowd' = 'demo';
  private readonly primary: InferencePort;
  private readonly fallback: InferencePort;

  constructor(primary: InferencePort, fallback: InferencePort) {
    this.primary = primary;
    this.fallback = fallback;
  }

  get mode(): 'demo' | 'crowd' {
    return this.currentMode;
  }

  get model(): string {
    return this.primary.model;
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    let started = false;
    try {
      for await (const event of this.primary.stream(request, signal)) {
        started = true;
        // 最初のイベントが出た時点で実エンジンを確定させる。ハンドラは done で
        // イテレータを break するため、ループ後の代入では反映されない。
        this.currentMode = this.primary.mode;
        yield event;
      }
      return;
    } catch (error) {
      const reason = sanitizeError(error);
      if (started) {
        this.currentMode = this.primary.mode;
        yield { type: 'error', message: reason };
        return;
      }
      if (signal.aborted) return;

      this.currentMode = this.fallback.mode;
      for await (const event of this.fallback.stream(request, signal)) {
        if (event.type === 'meta') {
          yield {
            type: 'meta',
            meta: {
              ...event.meta,
              engine: 'demo',
              notice: `Crowd unavailable; demo engine is responding (${reason}).`,
            },
          };
        } else {
          yield event;
        }
      }
    }
  }
}
