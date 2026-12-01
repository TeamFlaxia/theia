# Theia

**Flaxia Crowd の分散拡散言語モデルによるチャットサービス。**

Theia は、小さな拡散言語モデル（dLLM）を複数の Crowd ノードで非同期に走らせ、
各ノードが返すトークン分布を confidence と鮮度で重み付けしてマージするチャット
サービスです。Self-Repulsion の count penalty を含むマージ規則を実装し、参加
ノードと denoise の進捗を UI で可視化します。

## 現在の状態 — Theia Alpha（内部テスト限定）

> **`0.1.0-alpha.2` は内部テスト用の alpha です。本番リリースではありません。**
> 品質・安全性・性能の保証はせず、内部検証とアルゴリズム評価のみを目的とします。
- **ベース dLLM**: Qwen3.5-0.8B diffusion `qwen3.5-0.8b-diffusion`
  （Qwen3.5-0.8B-Base 由来、18 GatedDeltaNet + 6 full-attention、
  `qwen3.5-dllm` / Q8_0、814 MB）。Crowd の実 pin は
  `flaxia-crowd` の `model-manifest.json`（`models.dllm`）にあり、
  `RemydreScarlet/qwen3.5-0.8b-diffusion-GGUF` の immutable revision
  `093cbc2d…` を参照します。**diffusion SFT 前のゼロショット版**です。
- **既定は demo engine**: UI・ストリーミングを動かすデモ生成が既定で、
  起動時に base の実推論は行いません。Crowd は
  `THEIA_INFERENCE_MODE=crowd` の opt-in で、**demo への自動切り替えはありません**。
  接続できない場合は `error` SSE イベント（`crowd_unavailable`）と
  `/api/health` の `degraded` / `reason` に理由を出します。
- **Delta Canvas / LoRA expert も opt-in**: host reducer は `THEIA_ENSEMBLE=1`、
  expert の payload 送信は `THEIA_ENSEMBLE_SEND_EXPERT=1` で有効化します。
  LoRA adapter は**内部テスト用の成果物**であり、Crowd 側の T5（adapter pin と
  `theia-expert-*` capability の配布）が必要です。
- **旧 0.6B pin**: `RemydreScarlet/qwen3-0.6b-diffusion-bd3lm-GGUF`
  （`fd3fb197…`、Q4_0、342 MB）は `model-dev/` の検証用に残しています。
  `code` / `math` / `chat` は
  `RemydreScarlet/theia-lora-adapters` の immutable revision で公開しました。
  SHA-256 / サイズは [`model-dev/artifact.json`](model-dev/artifact.json) と
  [`model-dev/adapters.json`](model-dev/adapters.json) に記録し、
  `npm run validate:base` / `npm run validate:adapters -- --verify-download`
  で実ファイル照合（G0）が通ります。
  現在の `code` / `math` / `chat` adapter は**ゼロ重みの no-op** で、base の出力を
  そのまま保持します（学習済み expert ではありません）。

**明示的な制限（未完成 / 未検証）**
- 公開済み LoRA adapter は **ゼロ重みの no-op** であり、学習済みではありません。
  base の出力をそのまま保持するため、expert 固有の品質向上はありません。
  実学習済み adapter への差し替えが必要です。
- 認証もレート制限もありません。Public なデプロイはしないでください。
- メトリクス / ログ / トレース / アラートといった本番向け observability はありません。
- block / KV cache は限定的です（Qwen3.5 GDN の conv/recurrent prefix は再利用しますが、active block は毎 step forward します）。長いコンテキストや高スループットの実装はまだありません。
- Qwen3.5 zero-shot 版は **WASM で 1 forward 約10秒**（4トークン/2ステップで約20秒）
  と遅く、Theia の <5秒 gate には未達です。GDN prefix cache と量子化の最適化が必要です。
- Qwen3.5 zero-shot 版は diffusion SFT 前で、品質・安全性の評価はありません。

リリース / タグ / ロールバック手順は [docs/release.md](docs/release.md) を参照。

### 同じページを Crowd ノードとして使う（内部テスト alpha）

Theia のページは、チャット UI そのままに Flaxia Crowd のノードにもなれます。
ブラウザで Flaxia の同意バナーが表示され、訪問者が「同意して開始」を押した
場合にだけ `theia-inference` タスクを実行します。同意しなければノードは
起動しません。ノードのバンドルは `/crowd/v0.11.7-0/` から同一オリジンで
配信されます。

これは Theia Alpha の内部検証用の機能です。公開済み LoRA adapter は
ゼロ重みの no-op であり学習済みではないため、品質は保証されません。

---

## 特徴

- **ChatGPT に近い UI** — 左サイドバー、ストリーミング、コンポーザー、Swarm パネル。
- **青 × 白の紙面** — フラクタルノイズ SVG を multiply で重ねた紙の質感。
- **Self-Repulsion マージ** — confidence 重み付き確率平均＋ count penalty。PoE /
  logit 平均 / 確率平均も選択可能。
- **Delta Canvas** — 共有テキストに対する expert の `replace` 差分を証拠として
  蓄積し、margin / 持続 / cooldown / 改訂予算で決定的に確定する。詳細は
  [docs/delta-canvas.md](docs/delta-canvas.md)。
- **ベンダーロックインなし** — core と HTTP ハンドラは Web 標準のみ。Cloudflare
  Pages Functions は薄いアダプタで、Node でも静的ホスト＋任意の fetch ランタイム
  でも動く。詳細は [docs/vendor-neutrality.md](docs/vendor-neutrality.md)。
- **会話はローカル永続化** — `localStorage`（サーバーに送らない）。

---

## クイックスタート

```bash
npm install
npm run dev          # http://localhost:3100 （/api も同時に起動）
```

`npm run dev` は Vite のミドルウェアで portable handler を直接呼ぶため、
`wrangler` を必要としません。

### テスト / ビルド

```bash
npm test             # core / server / adapters / runtime / model-dev の全テスト
npm run typecheck
npm run build        # dist/ に静的 SPA
npm run preview
```

### Cloudflare Pages

```bash
npm run build
npx wrangler pages deploy dist --project-name theia
```

`functions/api/[[path]].ts` が `/api/*` を portable handler に委譲します。

### Cloudflare 以外（参照実装）

```bash
npm run build
npm run serve:node   # http://localhost:3100 （dist + /api を同一プロセスで配信）
```

`server/node.ts` は `node:http` だけで dist と `/api` を配信します。Cloudflare
固有のコードは `functions/api/[[path]].ts` だけです。

---

## 環境変数

| 変数                            | 既定              | 説明                                                   |
| ------------------------------- | ----------------- | ------------------------------------------------------ |
| `THEIA_INFERENCE_MODE`          | `demo`            | `demo` または `crowd`                                  |
| `THEIA_MODEL`                   | `theia-demo-2b`   | UI に表示するモデル名                                  |
| `THEIA_DEMO_DELAY_MS`           | `18`              | demo のトークン間隔（テストでは 0）                    |
| `CROWD_ORCHESTRATOR_URL`        | —                 | Crowd orchestrator のルート                            |
| `CROWD_API_KEY`                 | —                 | Crowd の API キー（secret）                            |
| `THEIA_CROWD_WORKLOAD`          | `theia-inference` | 投入する workload 名                                   |
| `THEIA_ALLOWED_ORIGIN`          | —                 | 設定時はこの Origin 以外を 403 で拒否                  |
| `THEIA_CROWD_ALLOWED_HOSTS`     | —                 | Crowd ホスト許可リスト（空の明示値は全拒否）           |
| `THEIA_CROWD_REPLICAS`          | `1`               | ヘッジ用レプリカ数（1〜4）                             |
| `THEIA_CROWD_POLL_MS`           | `25`              | 初回ポーリング間隔                                     |
| `THEIA_CROWD_MAX_POLL_MS`       | `600`             | ポーリング間隔の上限                                   |
| `THEIA_CROWD_TIMEOUT_MS`        | `120000`          | end-to-end 期限                                        |
| `THEIA_CROWD_FIRST_EVENT_MS`    | `300000`          | 最初の Crowd 応答までの予算（超過で fail）             |
| `THEIA_ENSEMBLE`                | —                 | `1` で Delta Canvas の host reducer を有効化           |
| `THEIA_ENSEMBLE_EXPERTS`        | `e0..e7`          | fan-out する expert ID（カンマ区切り、SDK 形式のみ）   |
| `THEIA_ENSEMBLE_SEND_EXPERT`    | —                 | `1` で payload に `expert` を送信（T5 以降）           |
| `THEIA_ENSEMBLE_MAX_ROUNDS`     | `64`              | denoise ラウンド上限（収束で早期停止）                 |
| `THEIA_ENSEMBLE_FIRST_EVENT_MS` | `30000`           | ラウンド内の最初の Crowd 応答までの予算（超過で fail） |
| `THEIA_CROWD_SUBSCRIBE`         | —                 | `1` で WS subscribe によるトークン受信を有効化         |
| `THEIA_TRAINING_LOG`            | —                 | `1` でコミットログを収集（既定は無効）                 |
| `THEIA_OFFLINE_TRAIN_CMD`       | —                 | オフライン CLI が JSON を渡す先（未設定なら stdout）   |

`.env.example` を参照。Cloudflare では secret を使う:

```bash
npx wrangler pages secret put CROWD_API_KEY --project-name theia
```

---

## API

### `GET /api/health`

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

`degraded` は Crowd を要求したが設定エラーまたは実行時エラーがあった場合に `true`
になり、そのときだけ `reason`（例: `crowd_not_configured` / `crowd_unavailable`）が
付きます。`crowd` を選んだリクエストが demo に置き換わることはありません。

### `POST /api/chat`

`text/event-stream` で `StreamEvent` を返します。

```ts
type StreamEvent =
  | { type: 'meta'; meta: SwarmMeta }
  | { type: 'token'; token: string }
  | { type: 'done'; usage?: { steps: number; tokens: number } }
  | { type: 'error'; message: string };
```

詳細は [docs/api.md](docs/api.md)。

---

## アーキテクチャ

```
functions/api/[[path]].ts   Cloudflare アダプタ（唯一の CF 依存）
          │
          ▼
src/lib/server/handler.ts   portable Request → Response
          │
          ▼
src/lib/server/compose.ts   環境変数 → アダプタ合成
          │
   ┌──────┴────────┐
   ▼               ▼
CrowdInference   DemoInference（明示選択時のみ）
   │               │
   └──────┬────────┘
          ▼
src/lib/core/               canvas / delta / confidence / convergence / ensemble / merge / demo（純関数）
```

- `src/lib/core/` — プラットフォーム非依存。Delta Canvas・マージ数学・デモ生成。
- `src/lib/ports/` — `InferencePort` などの境界。
- `src/lib/adapters/` — Crowd / demo / Crowd 不可時の error。fetch だけを使う。
- `src/lib/server/` — portable handler と composition root。
- `src/lib/chat/` — クライアント状態・SSE パーサ・会話ストア。
- `src/lib/components/` — UI。

---

## Crowd 接続（次の段階）

`CrowdInference` は `@flaxia/sdk` と同じ契約で `POST /crowd/tasks` に投入し、
`GET /crowd/tasks/:id` をポーリングします。

```jsonc
// POST /crowd/tasks
{
  "workload": "theia-inference",
  "payload": {
    "messages": [{ "role": "user", "content": "..." }],
    "model": "qwen-dlm-4b",
    "maxSteps": 128
  },
  "timeoutMs": 120000,
  "priority": 3
}
```

`theia-inference` workload は Crowd 側で実装済みです。`THEIA_CROWD_SUBSCRIBE=1`
を設定すると、submit が返す `subscribeToken` を使って `/crowd/subscribe` の
WebSocket から progress token を受け取ります（利用できない場合はポーリングへ
退避）。Delta Canvas を使う場合は `phase:'denoise'` と `canvas`（最大 16,000
文字）/ `round` / `steps` を送り、`result.deltas` を host が reduce します。

### LoRA expert（T5 以降）

`THEIA_ENSEMBLE=1` に加えて `THEIA_ENSEMBLE_SEND_EXPERT=1` を設定すると、
各 fan-out タスクの payload に `expert` を載せ、返った delta のうち
**そのタスクに割り当てた expert 名のものだけ**を reducer に渡します（別タスクの
expert を名乗る delta は捨てます）。既定は未設定（false）で、payload に
`expert` を送らない安全な動作です。

前提は Crowd 側が T5 で LoRA adapter を配布していることです。ノードは
`THEIA_LORA_ADAPTERS` による adapter pin と `theia-expert-<id>` capability を
持つ必要があります。adapter を読み込んだノードは expert なしの payload を
拒否するため、pin を有効にしたノードにはこのフラグも合わせて設定してください。
`THEIA_ENSEMBLE_EXPERTS` の ID は `@flaxia/sdk` と同じ形式（半角小文字英数字と
ハイフン、最大 51 文字）で、不正な値は `crowd_config_invalid` として demo へ
退避します。

---

## コミットログとオフタイム学習

`THEIA_TRAINING_LOG=1` のときだけ、Delta Canvas の各 round で `CommitRecord`
と `RoundStats` から平坦な `CommitLogEntry` を作り、`TrainingLogPort.append()`
へ渡します（既定は no-op）。ログ sink は `src/lib/server/training-log.ts` の
`createInMemoryTrainingLog()` が既定で、本番は KV / D1 などの外部 store を
`TrainingLogPort` として注入できます。

**推論中は学習しません**。ES / SFT / GRPO の JSON 化は純粋関数で、
別スケジュールの CLI（`scripts/offline-train.mjs`）だけが呼びます。

```bash
# ログをファイルへ書き出した後、オフラインで JSON を生成（既定は stdout）
npm run offline:train -- --task es --alpha 0.01 --input ./commits.json
npm run offline:train -- --task sft --lr 0.0001 --x 0.42 --input ./commits.json
npm run offline:train -- --task grpo --lr 0.0002 --x 0.7 --input ./commits.json

# THEIA_OFFLINE_TRAIN_CMD を設定すると、そのコマンドの stdin へ JSON を渡す
THEIA_OFFLINE_TRAIN_CMD='/opt/trainer/bin/train --expert code' npm run offline:train -- --task sft
```

`--input` を省略すると stdin から JSON 配列を読みます。出力例:

```json
{
  "task": "es",
  "alpha": 0.01,
  "samples": [
    {
      "expert": "code",
      "committedText": "Crowd",
      "confidence": 0.9,
      "margin": 0.4,
      "support": 2,
      "reward": 0.8
    }
  ]
}
```

SFT は `{ task, lr, x, samples: [{ text, weight, tokenProbs, ops }] }`、
GRPO は `{ task, lr, x, groupSize, groups: [{ conversationId, samples }] }`
（`samples` は `reward` とグループ内平均からの `advantage`）です。

> **報酬は推測（heuristic）です**: `reward = margin * support` という host の
> commit 決定の代用値であり、真の報酬ではありません。オフライン評価
> （canary の commit 生存率など）で必ず校正してください。
> prompt 全文はログに保存せず、`conversationId` は任意です。保持期間と
> opt-in 方針を運用で定めてください。

---

## 研究コンテキスト

- Self-Repulsive Sampling for Diffusion Language Models (arXiv:2609.39560)
- PoE-Bridge (arXiv:2606.08048)
- dLLM: Simple Diffusion Language Modeling (arXiv:2602.22661)

モデル選定はライセンス安全性を優先し、QwenDLM-4B（Apache-2.0）を本命、
Nemotron-Labs-Diffusion-3B を代替、Qwen3-0.6B-bd3lm をアルゴリズム検証用と
しています。本 alpha はこの 0.6B base（`qwen3-0.6b-diffusion-bd3lm`）を
内部テストのピンとして使います。4B 系は将来の候補であり、本 alpha に
学習済み重みは含まれません。

---

## ライセンス

AGPL-3.0。詳細は [LICENSE](LICENSE)。
