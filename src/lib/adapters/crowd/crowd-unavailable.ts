import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';

/**
 * Crowd が設定上使えないときのアダプタ。
 * demo へ切り替えず、安定コードの error イベントだけを返す。
 * 具体的な設定理由は /api/health の reason に別途出す。
 */
export class CrowdUnavailableInference implements InferencePort {
  readonly mode = 'crowd' as const;
  readonly model = 'qwen-dlm-4b';

  async *stream(_request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    if (signal.aborted) return;
    yield { type: 'error', message: 'crowd_unavailable' };
  }
}
