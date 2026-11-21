# Theia API

すべてのパスは `/api` 配下。実体は `src/lib/server/handler.ts` の portable
handler で、Cloudflare Pages Functions / Node / Vite dev から同じ関数を呼ぶ。

## GET /api/health

```json
{
  "ok": true,
  "service": "theia",
  "version": "0.1.0",
  "mode": "demo",
  "inference": "demo",
  "model": "theia-demo-2b"
}
```

- `mode` — 設定上どちらを狙っているか（`demo` / `crowd`）。
- `inference` — 実際に使われているアダプタ（fallback 時は `demo`）。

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
    "maxSteps": 128
  },
  "timeoutMs": 120000,
  "priority": 2
}
```

その後 `GET /crowd/tasks/:id` をポーリングし、`status === "done"` の
`result` からテキストを取り出す。`result.swarm` があれば `SwarmMeta` として
UI に反映する。

`theia-inference` workload が未実装の間は submit が失敗し、
`FallbackInference` が demo に切り替える（`meta.notice` に理由を明示）。
