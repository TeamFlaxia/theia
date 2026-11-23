import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';

/**
 * 本命の推論を試し、最初のイベントを返す前に失敗したらデモへ切り替える。
 *
 * 実エンジンがまだ無い期間に UI を止めないためのもの。フォールバックした
 * ことは meta.notice に明示し、黙ってごまかさない。
 */
export class FallbackInference implements InferencePort {
  readonly mode: 'demo' | 'crowd';
  private readonly primary: InferencePort;
  private readonly fallback: InferencePort;

  constructor(primary: InferencePort, fallback: InferencePort) {
    this.mode = 'demo';
    this.primary = primary;
    this.fallback = fallback;
  }

  get model(): string {
    return this.primary.model;
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    let started = false;
    let reason = 'unknown error';
    try {
      for await (const event of this.primary.stream(request, signal)) {
        started = true;
        yield event;
      }
      return;
    } catch (error) {
      reason = error instanceof Error ? error.message : String(error);
      if (started) {
        yield { type: 'error', message: reason };
        return;
      }
    }

    if (signal.aborted) return;

    for await (const event of this.fallback.stream(request, signal)) {
      if (event.type === 'meta') {
        yield {
          type: 'meta',
          meta: {
            ...event.meta,
            engine: 'demo',
            notice: `Crowd に接続できないため demo で応答しています: ${reason}`,
          },
        };
      } else {
        yield event;
      }
    }
  }
}
