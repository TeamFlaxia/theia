import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig, type Plugin } from 'vite';
import { sendWebResponse, toWebRequest } from './server/http-adapter.ts';
import { createDeps } from './src/lib/server/compose.ts';
import { handleApi } from './src/lib/server/handler.ts';

/**
 * `npm run dev` だけで /api も動かすためのミドルウェア。
 *
 * Cloudflare の `wrangler pages dev` を使わなくても、Pages Functions と
 * まったく同じ portable handler を叩ける。これもベンダーロックイン解除の
 * 一部（開発時に特定ベンダーの CLI を必須にしない）。
 */
function theiaApi(): Plugin {
  return {
    name: 'theia-api-dev',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!req.url?.startsWith('/api/')) {
          next();
          return;
        }
        void (async () => {
          try {
            const origin = `http://${req.headers.host ?? 'localhost:3100'}`;
            const request = await toWebRequest(req, origin, res);
            const response = await handleApi(request, createDeps(process.env));
            await sendWebResponse(res, response);
          } catch {
            res.statusCode = 500;
            res.setHeader('content-type', 'application/json; charset=utf-8');
            res.end(JSON.stringify({ error: 'dev_api_failed' }));
          }
        })();
      });
    },
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!req.url?.startsWith('/api/')) {
          next();
          return;
        }
        void (async () => {
          try {
            const origin = `http://${req.headers.host ?? 'localhost:3100'}`;
            const request = await toWebRequest(req, origin, res);
            const response = await handleApi(request, createDeps(process.env));
            await sendWebResponse(res, response);
          } catch {
            res.statusCode = 500;
            res.setHeader('content-type', 'application/json; charset=utf-8');
            res.end(JSON.stringify({ error: 'preview_api_failed' }));
          }
        })();
      });
    },
  };
}

export default defineConfig({
  plugins: [
    // SvelteKit 3 takes its config here; svelte.config.js is no longer read.
    sveltekit({
      adapter: adapter({
        pages: 'dist',
        assets: 'dist',
        fallback: 'index.html',
        precompress: false,
        strict: false,
      }),
      files: { assets: 'public' },
    }),
    tailwindcss(),
    theiaApi(),
  ],
  server: {
    port: 3100,
  },
});
