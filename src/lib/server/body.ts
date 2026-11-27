/**
 * `Content-Length` を信じず、実際に読み取ったバイト数で上限を強制する。
 * Cloudflare Pages でも Node でも同じ挙動になるよう、Request のストリームだけを見る。
 */

type ReadResult =
  | { ok: true; value: unknown }
  | { ok: false; status: number; error: string };

export async function readJsonBounded(request: Request, maxBytes: number): Promise<ReadResult> {
  if (!request.body) return { ok: false, status: 400, error: 'invalid_json' };
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) {
        await reader.cancel().catch(() => undefined);
        return { ok: false, status: 413, error: 'payload_too_large' };
      }
      chunks.push(value);
    }
  } catch {
    return { ok: false, status: 400, error: 'invalid_json' };
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // already released
    }
  }

  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return { ok: true, value: JSON.parse(new TextDecoder().decode(bytes)) };
  } catch {
    return { ok: false, status: 400, error: 'invalid_json' };
  }
}
