import { cpSync, existsSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import tailwindcss from '@tailwindcss/vite';
import type { Connect } from 'vite';
import { defineConfig, loadEnv, type Plugin } from 'vite';
import { originFrom, sendWebResponse, toWebRequest } from './server/http-adapter.ts';
import { CROWD_NODE_VERSION, crowdNodeEntry } from './src/lib/crowd-node.ts';
import { createDeps } from './src/lib/server/compose.ts';
import { handleApi } from './src/lib/server/handler.ts';
import { apiFailure } from './src/lib/server/http-error.ts';

/**
 * `npm run dev` / `npm run preview` だけで /api も動かすためのミドルウェア。
 * Cloudflare の wrangler を使わず、Pages Functions と同じ handler を叩ける。
 */
let envOverride: NodeJS.ProcessEnv = process.env;

export function apiMiddleware(
  req: Connect.IncomingMessage,
  res: import('node:http').ServerResponse,
  next: Connect.NextFunction,
  label: string,
): void {
  const url = new URL(req.url ?? '/', originFrom(req, 3100));
  if (url.pathname !== '/api' && !url.pathname.startsWith('/api/')) {
    next();
    return;
  }
  void (async () => {
    try {
      const origin = originFrom(req, 3100);
      const request = await toWebRequest(req, origin, res);
      const response = await handleApi(request, createDeps(envOverride));
      await sendWebResponse(res, response);
    } catch (error) {
      if (res.headersSent || res.writableEnded) {
        res.destroy();
        return;
      }
      const failure = apiFailure(label, error);
      res.statusCode = failure.status;
      res.setHeader('content-type', 'application/json; charset=utf-8');
      res.end(failure.body);
    }
  })();
}

function theiaApi(): Plugin {
  return {
    name: 'theia-api',
    configureServer(server) {
      server.middlewares.use((req, res, next) => apiMiddleware(req, res, next, 'dev_api'));
    },
    configurePreviewServer(server) {
      server.middlewares.use((req, res, next) => apiMiddleware(req, res, next, 'preview_api'));
    },
  };
}

const crowdNodeSrc = 'node_modules/@flaxia/node/dist';
const crowdNodePrefix = crowdNodeEntry().slice(0, -'index.js'.length);
const crowdMime: Record<string, string> = {
  js: 'application/javascript',
  mjs: 'application/javascript',
  wasm: 'application/wasm',
  json: 'application/json',
  map: 'application/json',
  css: 'text/css',
  html: 'text/html',
  png: 'image/png',
  svg: 'image/svg+xml',
};

/**
 * `@flaxia/node` のビルド済み dist をバージョン付きパスへそのまま配置する。
 * index.js は相対 import と `new URL(..., import.meta.url)` で wasm / worker
 * を読むため、再バンドルせずファイル構成を保つ。2 つの wasm
 * （通常版と scalar 版）も個別のアセットとして残す。
 */
function crowdNodeAssets(): Plugin {
  return {
    name: 'crowd-node-assets',
    apply: 'build',
    closeBundle() {
      if (!existsSync(crowdNodeSrc)) throw new Error('@flaxia/node is not installed; run npm ci');
      const dest = resolve('dist', `crowd/v${CROWD_NODE_VERSION}-0`);
      rmSync(dest, { recursive: true, force: true });
      cpSync(crowdNodeSrc, dest, {
        recursive: true,
        filter: (src) =>
          !/(^|[\\/])__tests__([\\/]|$)/.test(src) &&
          !/\.d\.ts(\.map)?$/.test(src) &&
          !/\.map$/.test(src),
      });
      for (const wasm of ['friedflaxia_wasm_bg.wasm', 'friedflaxia_wasm_bg.scalar.wasm']) {
        const file = join(dest, wasm);
        if (!existsSync(file) || !statSync(file).isFile()) {
          throw new Error(`Crowd node asset missing: ${wasm}`);
        }
      }
      console.log(`Crowd node ${CROWD_NODE_VERSION} copied to dist/crowd/v${CROWD_NODE_VERSION}-0`);
    },
  };
}

/** dev では静的コピーStep がないため、同じパスを node_modules から配信する。 */
function crowdNodeDev(): Plugin {
  return {
    name: 'crowd-node-dev',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const pathname = (req.url ?? '').split('?')[0];
        if (!pathname.startsWith(crowdNodePrefix)) return next();
        const relative = pathname.slice(crowdNodePrefix.length);
        if (!relative || relative.includes('..')) return next();
        const file = join(crowdNodeSrc, relative);
        if (!existsSync(file) || !statSync(file).isFile()) return next();
        res.setHeader(
          'content-type',
          crowdMime[relative.split('.').pop() ?? ''] ?? 'application/octet-stream',
        );
        res.setHeader('cache-control', 'no-store');
        res.end(readFileSync(file));
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const fileEnv = loadEnv(mode, process.cwd(), '');
  envOverride = { ...process.env, ...fileEnv } as NodeJS.ProcessEnv;
  return {
    build: {
      // /crowd/* はビルド済みバンドルを実行時に読むだけなので bundler 対象外。
      rollupOptions: { external: (id) => id.startsWith('/crowd/') },
    },
    plugins: [
      // SvelteKit 3 takes its config here; svelte.config.js is no longer read.
      theiaApi(),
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
      crowdNodeAssets(),
      crowdNodeDev(),
    ],
    server: { port: 3100 },
  };
});
