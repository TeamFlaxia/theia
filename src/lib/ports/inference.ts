import type { ChatRequest, StreamEvent } from '../core/types.ts';

/**
 * 推論の境界。
 *
 * 実装（デモ / Crowd / 将来のセルフホスト dLLM）はこのインターフェースだけを
 * 満たせばよく、HTTP ハンドラや UI は実行環境を知らない。
 */
export interface InferencePort {
  readonly mode: 'demo' | 'crowd';
  readonly model: string;
  stream(request: ChatRequest, signal: AbortSignal): AsyncIterable<StreamEvent>;
}
