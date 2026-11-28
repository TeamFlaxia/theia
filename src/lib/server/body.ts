/**
 * `Content-Length` を信じず、実際に読み取ったバイト数で上限を強制する。
 * Cloudflare Pages でも Node でも同じ挙動になるよう、Request のストリームだけを見る。
 */

type ReadResult = { ok: true; value: unknown } | { ok: false; status: number; error: string };
type TextResult = { ok: true; text: string } | { ok: false; status: number; error: string };

/**
 * ストリームを実バイト数付きで読む。`guard` を渡すと各 read と競争し、
 * abort / deadline で中断できる（その場合は guard のエラーをそのまま投げる）。
 */
export async function readTextBounded(
  body: ReadableStream<Uint8Array> | null | undefined,
  maxBytes: number,
  guard?: Promise<never>,
): Promise<TextResult> {
  if (!body) return { ok: false, status: 400, error: 'invalid_json' };
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  let guardWon = false;
  try {
    for (;;) {
      const { done, value } = guard
        ? await Promise.race([reader.read(), guard])
        : await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) {
        await reader.cancel().catch(() => undefined);
        return { ok: false, status: 413, error: 'payload_too_large' };
      }
      chunks.push(value);
    }
  } catch (error) {
    // 期限 / abort による中断は呼び出し側へ伝える（fail-open にしない）。
    if (guard) {
      guardWon = true;
      throw error;
    }
    return { ok: false, status: 400, error: 'invalid_json' };
  } finally {
    // Promise.race が guard 側で決着した場合、reader.read() が残ったままに
    // ならないよう先に cancel してからロックを解放する。
    if (guardWon) await reader.cancel().catch(() => undefined);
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
  return { ok: true, text: new TextDecoder().decode(bytes) };
}

export async function readJsonBounded(request: Request, maxBytes: number): Promise<ReadResult> {
  const read = await readTextBounded(request.body, maxBytes);
  if (!read.ok) return read;
  try {
    return { ok: true, value: JSON.parse(read.text) };
  } catch {
    return { ok: false, status: 400, error: 'invalid_json' };
  }
}
