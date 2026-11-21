# ベンダーロックイン解除の方針

Theia は「いまは Cloudflare Pages で動かすが、将来は Cloudflare でなくても
よい」という前提で設計している。ロックインを避けるための境界をここに明示する。

## 原則

1. **core は Web 標準だけ** — `src/lib/core/` は `Request` / `Response` /
   `fetch` / `AbortSignal` 以外の実行環境 API を知らない。
2. **HTTP ハンドラは portable** — `handleApi(request, deps)` は Web 標準の
   `Request` を受け取り `Response` を返す。Cloudflare / Node / Vite dev /
   Deno / Bun のどれからでも呼べる。
3. **Cloudflare 依存は 1 ファイル** — `functions/api/[[path]].ts` だけが
   `PagesFunction` と `context.env` を知る。
4. **状態は外に漏らさない** — 会話履歴はブラウザの `localStorage`。D1 / KV /
   R2 などのバインディングを core に持ち込まない。
5. **推論はポート越し** — `InferencePort` の実装（demo / Crowd / 将来の
   セルフホスト dLLM）を差し替えても UI とハンドラは変わらない。

## 差し替えポイント

| レイヤ   | Cloudflare            | 代替                                         |
| -------- | --------------------- | -------------------------------------------- |
| 静的配信 | Pages                 | 任意の静的ホスト / CDN                       |
| API      | Pages Functions       | `server/node.ts` / Hono / Deno / Bun         |
| 会話保存 | ブラウザ localStorage | 変更不要（サーバー保存するなら新しい port）  |
| 推論     | `CrowdInference`      | `DemoInference` / セルフホスト dLLM アダプタ |
| 設定     | `context.env`         | `process.env` / 任意の config loader         |

## 新しいホストを足す手順

1. HTTP サーバーで `toWebRequest` 相当を作る（Node は `server/http-adapter.ts`）。
2. `createDeps(env)` に環境変数を渡す。
3. `handleApi(request, deps)` の `Response` をホストのレスポンスに流す。
4. 静的 `dist/` を配信する。

これだけで Cloudflare を外せる。`server/node.ts` がその参照実装。

## 避けているもの

- Cloudflare の Durable Objects / D1 / KV / R2 への依存
- `wrangler` を開発時に必須にすること（`npm run dev` は Vite だけで動く）
- Workers 固有の `waitUntil` / `caches.default` への依存
- ベンダー固有のストリーミング API（SSE は標準の `ReadableStream`）

## 将来の検討

- 会話のサーバー保存が必要になったら `ConversationStore` port を追加し、
  Cloudflare KV / SQLite / Postgres のアダプタを用意する。
- 認証が必要になったら `AuthPort` を追加する。core には入れない。
- レート制限はホスト層（Cloudflare の Rate Limiting / Node の middleware）で
  行い、core には入れない。
