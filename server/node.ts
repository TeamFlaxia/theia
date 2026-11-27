/**
 * Cloudflare 以外で動かすための参照実装。
 *
 * `npm run build && npm run serve:node` で dist と /api を同じプロセスから
 * 配信する。ここが「ベンダーロックイン解除」の実体で、Pages Functions と
 * 同じ portable handler を呼んでいるだけ。
 */

import { readFile, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createDeps } from '../src/lib/server/compose.ts';
import { handleApi } from '../src/lib/server/handler.ts';
import { sendWebResponse, toWebRequest } from './http-adapter.ts';

const PORT = Number(process.env.PORT ?? 3100);
const ROOT = fileURLToPath(new URL('../dist/', import.meta.url));

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.woff2': 'font/woff2',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
};

async function serveStatic(
  pathname: string,
): Promise<{ body: Buffer; type: string; cache: string }> {
  const decoded = decodeURIComponent(pathname);
  const relative = decoded === '/' ? '/index.html' : decoded;
  const safe = normalize(relative).replace(/^(\.\.[/\\])+/, '');
  let filePath = join(ROOT, safe);

  try {
    const info = await stat(filePath);
    if (info.isDirectory()) filePath = join(filePath, 'index.html');
  } catch {
    // SPA fallback
    filePath = join(ROOT, 'index.html');
  }

  const body = await readFile(filePath);
  return {
    body,
    type: MIME[extname(filePath)] ?? 'application/octet-stream',
    cache: filePath.endsWith('index.html') ? 'no-cache' : 'public, max-age=3600',
  };
}

const server = createServer(async (req, res) => {
  try {
    const origin = `http://${req.headers.host ?? `localhost:${PORT}`}`;
    const url = new URL(req.url ?? '/', origin);

    if (url.pathname.startsWith('/api/')) {
      const request = await toWebRequest(req, origin, res);
      const response = await handleApi(request, createDeps(process.env));
      await sendWebResponse(res, response);
      return;
    }

    const file = await serveStatic(url.pathname);
    res.statusCode = 200;
    res.setHeader('content-type', file.type);
    res.setHeader('cache-control', file.cache);
    res.end(file.body);
  } catch (error) {
    const malformed = error instanceof URIError;
    res.statusCode = malformed ? 400 : 500;
    res.setHeader('content-type', 'application/json; charset=utf-8');
    res.end(JSON.stringify({ error: malformed ? 'invalid_path' : 'internal_error' }));
  }
});

server.listen(PORT, () => {
  console.log(`Theia (node) listening on http://localhost:${PORT}`);
});
