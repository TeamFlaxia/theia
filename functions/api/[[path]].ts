/**
 * Cloudflare Pages Functions アダプタ。
 *
 * ここだけが Cloudflare を知る。実体は src/lib/server/handler.ts の
 * portable handler で、Node 実装（server/node.ts）と同じ関数を呼ぶ。
 */
import { createDeps } from '../../src/lib/server/compose.ts';
import { handleApi } from '../../src/lib/server/handler.ts';

interface Env {
  THEIA_INFERENCE_MODE?: string;
  THEIA_MODEL?: string;
  THEIA_DEMO_DELAY_MS?: string;
  CROWD_ORCHESTRATOR_URL?: string;
  CROWD_API_KEY?: string;
  THEIA_CROWD_WORKLOAD?: string;
}

export const onRequest: PagesFunction<Env> = async (context) => {
  return handleApi(context.request, createDeps(context.env));
};
