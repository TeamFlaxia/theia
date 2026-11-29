# Theia API

すべてのパスは `/api` 配下。実体は `src/lib/server/handler.ts` の portable
handler で、Cloudflare Pages Functions / Node / Vite dev から同じ関数を呼ぶ。

## GET /api/health

```json
{
  "ok": true,
  "service": "theia",
  "version": "0.1.0-alpha.2",
  "mode": "demo",
  "inference": "demo",
  "degraded": false,
  "model": "theia-demo-2b"
}
```

Crowd を要求したが使えない場合（`handler.ts`）:

```json
{
  "ok": true,
  "service": "theia",
  "version": "0.1.0-alpha.2",
  "mode": "crowd",
  "inference": "crowd",
  "degraded": true,
  "reason": "crowd_not_configured",
  "model": "qwen-dlm-4b"
}
```

- `mode` — 設定上どちらを狙っているか（`demo` / `crowd`）。
- `inference` — 選択されたアダプタ。`crowd` モードでは demo に切り替わらず、
  設定エラー時も `crowd`（`CrowdUnavailableInference`）のまま。
- `degraded` — `mode` が `crowd` で、設定エラーまたは直近の Crowd 失敗がある場合に `true`。
- `reason` — degradation の固定コード（例: `crowd_not_configured` /
  `crowd_config_invalid` / 実行時の `crowd_unavailable`）。値がない場合は JSON から
  省略されます。内部情報は含みません。

`demo` は `THEIA_INFERENCE_MODE=demo` のときだけ使われます。Crowd を選んだ
リクエストが demo のトークンや `meta.notice` に置き換わることはありません。

この alpha は内部テスト用です。認証 / レート制限はなく、本番向けの
observability もありません。`GET /api/health` は匿名で到達可能なので、
非ローカル環境では `THEIA_ALLOWED_ORIGIN` を必ず設定してください。

## POST /api/chat

リクエスト:

```json
{
  "messages": [{ "role": "user", "content": "Theia の仕組みを教えて" }],
  "model": "qwen-dlm-4b",
  "conversationId": "conv_...",
  "maxSteps": 128
}
```

制限:
- `messages` は 1〜64 件。
- 合計 64,000 文字まで。
- ボディは 256 KiB まで。

レスポンスは `text/event-stream`。各イベントは `data: <json>\n\n`。

```ts
type StreamEvent =
  | { type: 'meta'; meta: SwarmMeta }
  | { type: 'token'; token: string }
  | { type: 'done'; usage?: { steps: number; tokens: number } }
  | { type: 'error'; message: string };
```

`SwarmMeta`:

```ts
interface SwarmMeta {
  engine: 'demo' | 'crowd';
  model: string;
  paths: number;
  nodes: SwarmNode[];
  merge: {
    rule: 'confidence-count' | 'logit-mean' | 'probability-mean' | 'poe';
    temperature: number;
    strength: number;
    steps: MergeStep[];
  };
  notice?: string;
}
```

### ストリーム例

```
data: {"type":"meta","meta":{...}}

data: {"type":"token","token":"Theia"}

data: {"type":"token","token":" は"}

data: {"type":"done","usage":{"steps":128,"tokens":42}}
```

### エラー

| ステータス | 意味                                |
| ---------- | ----------------------------------- |
| 400        | JSON 不正、または `messages` が不正 |
| 413        | ボディが大きすぎる                  |
| 404        | 未知のパス                          |

推論中のエラーは HTTP ステータスではなく `{"type":"error"}` イベントで返る。

## Crowd 連携

`THEIA_INFERENCE_MODE=crowd` かつ `CROWD_ORCHESTRATOR_URL` / `CROWD_API_KEY`
が設定されている場合、`CrowdInference` が次の契約で投入する:

```
POST {CROWD_ORCHESTRATOR_URL}/crowd/tasks
Authorization: Bearer {CROWD_API_KEY}

{
  "workload": "theia-inference",
  "payload": {
    "messages": [...],
    "model": "qwen-dlm-4b",
    "phase": "generate",
    "steps": 32,
    "maxNewTokens": 64,
    "maxSteps": 128
  },
  "timeoutMs": 120000,
  "priority": 3
}
```

その後 `GET /crowd/tasks/:id` をポーリングし、`status === "done"` の
`result` からテキストを取り出す。`result.swarm` は旧 swarm 時代の任意
フィールドで、SDK 0.8.0 以降は返らない。UI の `SwarmMeta` は
`buildSwarmMeta` のフォールバックを使う。

`theia-inference` が利用できない場合（Crowd 未設定・設定不正・5xx・タイムアウト）は
demo に切り替えず、`{"type":"error","message":"crowd_unavailable"}` イベントを
返します。`/api/health` の `degraded` / `reason` にも反映されます。
