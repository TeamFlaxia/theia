# オフタイム Adapter ファクトリ設計

## 設計原則

```
[推論パス]  Theia base + pin 済み expert LoRA  →  fan-out  →  reduce  →  commit
                         │
                         │ commit 実績をログに出す（学習はしない）
                         ▼
[オフタイム]  ログ → SFT データ → 特化 LoRA 再学習 → GGUF → SHA pin → canary → 差し替え
```

- **推論中にモデルを作らない／更新しない**。
- base は Theia 側で先に作って固定する。Crowd は後から**特化 LoRA をちょっとずつ**作る。
- 学習ジョブは別プロセス／別スケジュールで動かし、成果物は **immutable pin** としてのみ配布する。

---

## 1. 構成

| コンポーネント  | 責務                                                | 配置                           |
| --------------- | --------------------------------------------------- | ------------------------------ |
| Base model      | Qwen 小型 AR → A2D → BD3LM、Q4_0 GGUF               | Theia / 事前に用意、変更しない |
| Expert LoRA     | base に対する特化 adapter（code/math/chat…）        | Crowd ノード、pin で配布       |
| Commit log      | `RoundStats` / `CommitRecord` / 受理 delta / prompt | Theia host、永続化             |
| Adapter factory | ログ → SFT データ → LoRA 学習 → GGUF → pin          | オフラインジョブ               |
| Pin registry    | `THEIA_LORA_ADAPTERS` の実例と SHA                  | デプロイ設定                   |
| Canary gate     | 新 pin を一部ノードに配置し比較                     | Coordinator / capability       |

---

## 2. オフライン学習パイプライン

### Step 1 — ログ収集（推論中は軽量に）

`EnsembleInference.stream()` の各 round で次を永続化:
- `canvas.version` / `round` / `messages`（必要ならハッシュのみ）
- 各 delta: `id`, `expert`, `confidence`, `tokenProbs`, `ops`
- `RoundStats`: `received / applied / rejected* / commits / agreement / gateReasons`
- `CommitRecord`: `spanId / text / expertSupport / weight / margin`
- レイテンシと `degraded` 状態

**プライバシー**: prompt 全文を保存する場合は opt-in・保持期間・スコープ分離を必須化。
最初はハッシュ＋commit テキストのみでも学習データになる。

### Step 2 — SFT データ生成（オフライン）

採用条件:
- `reliability(expert) ≥ τ`
- `margin ≥ m`
- `support ≥ 2`（単一 expert の自己強化を避ける）
- 近傍重複の除去

出力形式: `(prompt, 勝者 span text, weight)` の response-only 例。
既存 SFT レシピ（`block=32`, `seq=512`, scheduler weight, 右シフトなし）を再利用。

### Step 3 — 特化 LoRA を少しずつ作る

- 一度に全 expert を更新しない。**1 ジョブ = 1 expert = 1 新 revision**
- 学習: PEFT LoRA、r=32 / α=64、target=attention+ffn
- 忘却対策: replay buffer / L2-SP / 低 LR。旧 adapter をアンカーに差分だけ学習
- 評価: 元ドメイン held-out 回帰、C6 ECE、commit 生存率（canary 前のオフライン指標）

### Step 4 — GGUF 化と pin

- `qwen3-dllm-lora` GGUF（RQ3 のコンバータを使用／要実装）
- 不変 URL（`/resolve/<40hex>/`）に公開
- `sha256` / `maxBytes` / `revision` を記録し、`THEIA_LORA_ADAPTERS` の新エントリを作る
- `model-dev/artifact.json` を更新し、`validateArtifact` + `validatePinned` を通す

### Step 5 — Canary → 差し替え

1. 新 pin を**一部ノード**だけに設定（`theia-expert-<id>` capability は同じ）
2. 旧 pin と新 pin を Compare: 生存率 / churn / ECE / TTFT
3. 改善したら全ノードへロールアウト。悪化したら旧 pin に即戻す
4. **同じ expert id で重みだけ替える場合、reliability をリセットするか新 id にするかを明示决定**
   （古い較正が新しい重みに適用されるのを防ぐ）

---

## 3. スケジュール例

| 時間帯     | ジョブ                                                  |
| ---------- | ------------------------------------------------------- |
| 01:00      | 前日の commit ログを集約、SFT データ生成                |
| 02:00      | expert 1 つだけ再学習（ローテーション: code→math→chat） |
| 03:00      | GGUF 化＋SHA pin 公開＋オフライン評価                   |
| 04:00      | canary 配置（5% ノード）                                |
| 翌日 01:00 | 指標比較で昇格／破棄                                    |

推論トラフィックが少ない時間帯のみ。**推論中は一切学習ジョブを起動しない**。

---

## 4. ゲート

- [ ] 学習ジョブが推論パスのレイテンシに影響しない（別プロセス／別リソース）
- [ ] 新 adapter が `loraExpert()` の期待 id を返す
- [ ] 旧adapter と新 adapter の両 pin が同時に存在し即ロールバック可能
- [ ] 同一 expert id の較正リセット方針が文書化されている
- [ ] オフライン評価で元ドメイン回帰なし
- [ ] canary で改善が確認できない限り昇格しない

---

## 5. ES / Federated の位置づけ

- **ES（2509.24372）**: 推論中ではなく **Step 3 のオフライン最適化**として使うならあり。
  報酬は host のオフライン再現（commit ログの再生）から作る。
- **Federated LoRA**: ノードから勾配を送らせる案は、オフタイムでも
  wasm に backward が無いのでまず使わない。ログを集めて host 側で学習する
  「ログベースのオフライン疑似 Federated」が現実的。
- **UWA / FedWeIT / AF-FCL**: 信頼度付きマージと選択的忘却の考え方だけを
  Step 2 / Step 3 の重み付けに流用する。
