/**
 * Cloudflare Pages Functions アダプタ。
 *
 * ここだけが Cloudflare を知る。実体は src/lib/server/handler.ts の
 * portable handler で、Node 実装（server/node.ts）と同じ関数を呼ぶ。
 */
import type { TheiaEnv } from '../../src/lib/server/compose.ts';
import { createDeps } from '../../src/lib/server/compose.ts';
import { handleApi } from '../../src/lib/server/handler.ts';

export const onRequest: PagesFunction<TheiaEnv> = async (context) => {
  return handleApi(context.request, createDeps(context.env));
};
