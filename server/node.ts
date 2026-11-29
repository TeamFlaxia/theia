/**
 * Cloudflare 以外で動かすための参照実装。
 *
 * `npm run build && npm run serve:node` で dist と /api を同じプロセスから
 * 配信する。ここが「ベンダーロックイン解除」の実体で、Pages Functions と
 * 同じ portable handler を呼んでいるだけ。
 */

import { readFile, realpath, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, normalize, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createDeps } from '../src/lib/server/compose.ts';
import { handleApi } from '../src/lib/server/handler.ts';
import { originFrom, sendWebResponse, toWebRequest } from './http-adapter.ts';

const PORT = Number(process.env.PORT ?? 3100);
const ROOT = fileURLToPath(new URL('../dist/', import.meta.url));
// リクエストごとに deps を作る（共有すると並行リクエストの状態が混線する）。
// 実行時の Crowd 失敗は error イベントと health の reason で伝える。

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
  if (decoded.includes('\0')) throw new URIError('nul byte in path');
  const safe = normalize(decoded === '/' ? '/index.html' : decoded);
  let filePath = join(ROOT, safe);
  const root = await realpath(ROOT).catch(() => resolve(ROOT));

  try {
    const info = await stat(filePath);
    if (info.isDirectory()) filePath = join(filePath, 'index.html');
  } catch (error) {
    if (
      (error as NodeJS.ErrnoException).code !== 'ENOENT' &&
      (error as NodeJS.ErrnoException).code !== 'ENOTDIR'
    )
      throw error;
    // SPA fallback
    filePath = join(ROOT, 'index.html');
  }

  // シンボリックリンクで ROOT 外へ脱出しないことを明示的に検証する。
  const target = await realpath(filePath).catch(() => resolve(filePath));
  const rel = relative(root, target);
  if (rel === '..' || rel.startsWith(`..${sep}`) || resolve(target) !== target) {
    throw new URIError('path outside root');
  }

  const body = await readFile(target);
  return {
    body,
    type: MIME[extname(filePath)] ?? 'application/octet-stream',
    cache: filePath.endsWith('index.html') ? 'no-cache' : 'public, max-age=3600',
  };
}

const server = createServer(async (req, res) => {
  try {
    const origin = originFrom(req, PORT);
    const url = new URL(req.url ?? '/', origin);

    if (url.pathname === '/api' || url.pathname.startsWith('/api/')) {
      const request = await toWebRequest(req, origin, res);
      const response = await handleApi(request, createDeps(process.env));
      await sendWebResponse(res, response);
      return;
    }

    const file = await serveStatic(url.pathname);
    res.statusCode = 200;
    res.setHeader('content-type', file.type);
    res.setHeader('cache-control', file.cache);
    res.setHeader('x-content-type-options', 'nosniff');
    // Crowd ノードは wasm をコンパイルし、同一オリジンの module worker と
    // オーケストレーターへの WebSocket を使うため、その分だけ緩める。
    res.setHeader(
      'content-security-policy',
      [
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob:",
        "worker-src 'self' blob:",
        "connect-src 'self' https: wss: blob: data:",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' https: blob: data:",
        "object-src 'none'",
        "frame-ancestors 'none'",
      ].join('; '),
    );
    res.end(file.body);
  } catch (error) {
    if (res.headersSent || res.writableEnded) {
      res.destroy();
      return;
    }
    const malformed = error instanceof URIError || (error as { status?: number })?.status === 413;
    res.statusCode = malformed ? ((error as { status?: number })?.status ?? 400) : 500;
    res.setHeader('content-type', 'application/json; charset=utf-8');
    res.setHeader('x-content-type-options', 'nosniff');
    res.end(JSON.stringify({ error: malformed ? 'invalid_request' : 'internal_error' }));
  }
});

server.listen(PORT, () => {
  console.log(`Theia (node) listening on http://localhost:${PORT}`);
});
