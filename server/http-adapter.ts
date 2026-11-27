import type { IncomingMessage, ServerResponse } from 'node:http';

const MAX_BODY_BYTES = 256 * 1024;

export class BodyTooLargeError extends Error {
  readonly status = 413;
  constructor() {
    super('request body too large');
    this.name = 'BodyTooLargeError';
  }
}

async function readBody(req: IncomingMessage): Promise<Uint8Array> {
  const declared = Number(req.headers['content-length'] ?? '0');
  if (Number.isFinite(declared) && declared > MAX_BODY_BYTES) throw new BodyTooLargeError();

  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    size += buffer.length;
    if (size > MAX_BODY_BYTES) throw new BodyTooLargeError();
    chunks.push(buffer);
  }
  return new Uint8Array(Buffer.concat(chunks));
}

/** Host ヘッダを検証して origin を作る。不正ならローカル既定に落とす。 */
export function originFrom(req: IncomingMessage, port: number): string {
  const host = req.headers.host;
  if (typeof host !== 'string' || !/^[A-Za-z0-9.:[\]-]+$/.test(host) || host.length > 255) {
    return `http://localhost:${port}`;
  }
  return `http://${host}`;
}

/** drain を待つが、切断・エラーでも必ず戻る。 */
function waitDrain(res: ServerResponse): Promise<void> {
  if (res.destroyed) return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => {
      res.off('drain', done);
      res.off('close', done);
      res.off('error', done);
      resolve();
    };
    res.once('drain', done);
    res.once('close', done);
    res.once('error', done);
  });
}

/** Node の IncomingMessage を Web 標準の Request に変換する。 */
export async function toWebRequest(
  req: IncomingMessage,
  origin: string,
  res?: ServerResponse,
): Promise<Request> {
  // ボディ読み取りより前に abort を配線しないと、アップロード中の切断を取りこぼす。
  const controller = new AbortController();
  const abort = () => controller.abort();
  req.once('aborted', abort);
  req.once('close', () => {
    if (!req.complete) abort();
  });
  if (res) {
    res.once('close', () => {
      if (!res.writableEnded) abort();
    });
  }

  const url = new URL(req.url ?? '/', origin);
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    if (Array.isArray(value)) {
      for (const item of value) headers.append(key, item);
    } else if (value !== undefined) {
      headers.set(key, value);
    }
  }

  const method = (req.method ?? 'GET').toUpperCase();
  const body = method === 'GET' || method === 'HEAD' ? undefined : await readBody(req);

  return new Request(url, {
    method,
    headers,
    body: body && body.length > 0 ? (body as unknown as BodyInit) : undefined,
    signal: controller.signal,
  });
}

/** Web 標準の Response を Node の ServerResponse に流す。 */
export async function sendWebResponse(res: ServerResponse, response: Response): Promise<void> {
  res.statusCode = response.status;
  if (!res.headersSent) {
    response.headers.forEach((value, key) => {
      res.setHeader(key, value);
    });
  }

  if (!response.body) {
    if (!res.writableEnded && !res.destroyed) res.end();
    return;
  }

  const reader = response.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (res.destroyed) {
        await reader.cancel().catch(() => undefined);
        break;
      }
      if (value && !res.write(Buffer.from(value))) await waitDrain(res);
    }
  } catch (error) {
    await reader.cancel().catch(() => undefined);
    if (!res.destroyed) res.destroy();
    throw error;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // already released
    }
    // headersSent は write() 後に true になるため、end() の条件に含めてはいけない。
    if (!res.writableEnded && !res.destroyed) {
      try {
        res.end();
      } catch {
        // peer went away
      }
    }
  }
}
