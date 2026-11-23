import { buildSwarmMeta, chunkText, composeReply, progressMeta } from '../../core/demo.ts';
import type { ChatRequest, StreamEvent } from '../../core/types.ts';
import type { InferencePort } from '../../ports/inference.ts';

export interface DemoInferenceOptions {
  model?: string;
  /** 1 チャンクあたりの待ち時間。テストでは 0 にする。 */
  tokenDelayMs?: number;
  paths?: number;
  totalSteps?: number;
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0 || signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      'abort',
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });
}

/**
 * 本物の dLLM が接続されるまでのデモ推論。
 *
 * 応答は決定論的で、`InferencePort` の形（meta → token* → done）を守る。
 * これにより UI / ハンドラを変えずに Crowd 実装へ差し替えられる。
 */
export class DemoInference implements InferencePort {
  readonly mode = 'demo' as const;
  readonly model: string;
  private readonly tokenDelayMs: number;
  private readonly paths: number;
  private readonly totalSteps: number;

  constructor(options: DemoInferenceOptions = {}) {
    this.model = options.model ?? 'theia-demo-2b';
    this.tokenDelayMs = options.tokenDelayMs ?? 18;
    this.paths = options.paths ?? 6;
    this.totalSteps = options.totalSteps ?? 128;
  }

  async *stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent> {
    const meta = buildSwarmMeta({
      model: this.model,
      paths: this.paths,
      totalSteps: this.totalSteps,
    });
    yield { type: 'meta', meta };

    const reply = composeReply(request.messages);
    const chunks = chunkText(reply);
    let emitted = 0;

    for (let index = 0; index < chunks.length; index += 1) {
      if (signal.aborted) return;
      await sleep(this.tokenDelayMs, signal);
      if (signal.aborted) return;
      yield { type: 'token', token: chunks[index] };
      emitted += 1;

      // 8 チャンクごとに denoise の進捗を更新する。
      if (index > 0 && index % 8 === 0) {
        yield { type: 'meta', meta: progressMeta(meta, (index + 1) / chunks.length) };
      }
    }

    if (signal.aborted) return;
    yield { type: 'meta', meta: progressMeta(meta, 1) };
    yield { type: 'done', usage: { steps: this.totalSteps, tokens: emitted } };
  }
}
