import { once } from 'node:events';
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
    response.headers.forEach((value, key) => res.setHeader(key, value));
  }

  if (!response.body) {
    if (!res.writableEnded) res.end();
    return;
  }

  const reader = response.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && !res.destroyed) {
        if (!res.write(Buffer.from(value))) await once(res, 'drain');
      }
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
    if (!res.writableEnded && !res.destroyed && !res.headersSent) {
      try {
        res.end();
      } catch {
        // peer went away
      }
    }
  }
}
