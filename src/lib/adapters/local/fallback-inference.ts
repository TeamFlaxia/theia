import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';
import { sanitizeError } from '../../server/security.ts';

/**
 * 本命の推論を試し、最初のイベントを返す前に失敗したらデモへ切り替える。
 *
 * `mode` と `model` は「実際に使ったエンジン」を反映する。ハンドラは done で
 * イテレータを break するため、状態は各イベントの時点で確定させる。
 */
export class FallbackInference implements InferencePort {
  /** ストリーム開始前は「要求されたエンジン」を反映する。 */
  private currentMode: 'demo' | 'crowd';
  private streamStarted = false;
  private readonly primary: InferencePort;
  private readonly fallback: InferencePort;
  private readonly onStatus?: (reason?: string) => void;

  constructor(
    primary: InferencePort,
    fallback: InferencePort,
    onStatus?: (reason?: string) => void,
  ) {
    this.primary = primary;
    this.fallback = fallback;
    this.onStatus = onStatus;
    this.currentMode = primary.mode;
  }

  get mode(): 'demo' | 'crowd' {
    return this.currentMode;
  }

  get model(): string {
    return this.currentMode === 'crowd' || !this.streamStarted
      ? this.primary.model
      : this.fallback.model;
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    this.streamStarted = true;
    let started = false;
    let finished = false;
    try {
      for await (const event of this.primary.stream(request, signal)) {
        started = true;
        this.currentMode = this.primary.mode;
        this.onStatus?.(undefined);
        if (event.type === 'done' || event.type === 'error') finished = true;
        yield event;
        if (finished) break;
      }
      this.currentMode = this.primary.mode;
      return;
    } catch (error) {
      if (signal.aborted || finished) return;
      const reason = sanitizeError(error, this.primary.mode);

      if (started) {
        this.currentMode = this.primary.mode;
        yield { type: 'error', message: reason };
        return;
      }

      this.currentMode = this.fallback.mode;
      this.onStatus?.(reason);
      for await (const event of this.fallback.stream(request, signal)) {
        if (event.type === 'meta') {
          yield {
            type: 'meta',
            meta: {
              ...event.meta,
              engine: 'demo',
              model: this.fallback.model,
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
