# RQ8–RQ10 — 継続学習 Research Plan

## 0. 結論（調査済み）

Theia は**既に学習信号を持っている**が、それを捨てている:
- `reliability`（Beta 事後）は `alpha/beta` を commit 生存で更新する（`confidence.ts:56-73`）
- だが `createEnsemble` は毎リクエスト新規生成し、`RoundStats` / `history` も unread
- つまり「学習データ」は存在するが**永続化されていない**

→ **最初にやるべきはモデル再学習ではなく、信号の実体化と host 側パラメータの学習可能化**。
→ 設計方針（ユーザー确定）: **推論中は一切モデルを作らない**。特化 LoRA の学習・差し替えは
オフタイムの別ジョブで行い、成果物は新 pin として公開する。
詳細は `06-offline-adapter-factory.md`。

---

## 1. 現在の学習信号（事実）

| 信号          | 実装                                                                   | 現状                                                 |
| ------------- | ---------------------------------------------------------------------- | ---------------------------------------------------- |
| `reliability` | `alpha/(alpha+beta)`、初期 0.5、勝者 α+1／敗者 β+1、観測 64 でスケール | リクエスト内のみ、破棄                               |
| `freshness`   | `decay^age`、`maxWeight=4` cap                                         | 固定 decay、勾配なし                                 |
| `stability`   | `ConfidenceContext` にフックがあるが常に 1                             | **空フック（最大の未活用余地）**                     |
| `RoundStats`  | received/applied/rejected*/commits/agreement/gateReasons/stopped       | 収集するが誰も読まない                               |
| `tokenProbs`  | `deltaConfidence = min(self, geomean)`                                 | **node 0.11.7 が 32 確率を付与（SPEC T1 実装済み）** |
| ECE           | C6 ゲートで定義のみ                                                    | 実計測なし                                           |

**自己教師の構造**: 正解ラベルは外部 judge ではなく **host 自身の commit 決定**。
したがって feedback loop（勝った expert がさらに勝ちやすい）があり、
独立 holdout と control 群が必須。

---

## 2. 候補の比較

| 案                        | 更新対象                               | リスク                                                    | 評価                   |
| ------------------------- | -------------------------------------- | --------------------------------------------------------- | ---------------------- |
| **a. host パラメータ**    | reliability / gate / decay / stability | 低（モデル不変・即ロールバック）                          | **最初に実装**         |
| b. LoRA 重み              | `lora_a`/`lora_b`                      | 高（wasm に update API 無し、pin 再配布、自己生成ラベル） | バッチで段階的に       |
| c. delta→疑似ラベル再 SFT | adapter / base                         | 中高（ラベルノイズ）                                      | a のログが溜まってから |
| d. federated 集約         | LoRA delta の加重平均                  | 最高（backward 無、RQ6 と冲突）                           | 最後／別プレーン       |

---

## 3. arXiv:2509.24372 の使い方

**実在**: _Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning_
（ICML 2026, https://arxiv.org/abs/2509.24372, code: https://github.com/VsonicV/es-at-scale）

要点:
- 全パラメータに対しガウス摂動 `ε` を注入し、**スカラー報酬のみ**で更新:
  `θ_t = θ_{t-1} + α·(1/N)Σ Z_n ε_n`（`Z_n` は報酬の z-score）
- プロセス間でやり取りするのは **seed とスカラー報酬のみ**（重みも勾配も送らない）
- 逆伝播不要 → Theia の forward-only / WASM ノードと相性が良い

> **注**: 以下の ES 写像は「推論中に更新する」案として書かれているが、
> 確定設計では**採用しない**。ES を使うならオフライン学習ジョブ側（Step 3）で
> commit ログを再生して報酬を作る形に読み替えること。

Theia への写像（参考・推論中は採用しない）:
1. host がイテレーション t のシード `s_1..s_N` を fan-out
2. 各ノードが LoRA A/B に `σ·ε` を in-place 適用 → denoise → スカラー `R_n` を返し復元
3. host が seed から ε を再構成し `Δ = α/N·ΣZ_nε` を adapter へ加算
4. 既存の Delta Canvas reduce と commit 判定を **そのまま報酬関数**に使う

**不確実性（要実験）**:
- seed 再現性が WASM / ネイティブ混在でビット単位一致する保証なし
- 論文は AR LLM のみで dLLM / LoRA / 継続学習の実験なし
- 評価の決定的性は greedy decoding 依存 → Theia は `denoise_step` を固定シードで回す必要
- LoRA→GGUF 経路（RQ3）が無いと更新結果を配布できない

---

## 4. Federated LoRA 先行研究の使い分け

| 研究                                                                      | Theia への流用                                 | 判断                                                                          |
| ------------------------------------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------- |
| FedDF (NeurIPS 2020) / FedBE (ICLR 2021) / UWA (UAI 2026) / FedUAF (2026) | 重み平均ではなく **信頼度付き予測マージ**      | **理論的根拠として採用**。Theia の `confidence×reliability` を正当化          |
| FedWeIT (ICML 2021)                                                       | global/sparse 分解＋信頼度で特化部分を選択転送 | 概念採用（転送対象は Theia ではテキスト候補）                                 |
| AF-FCL (ICLR 2024)                                                        | credibility による選択的忘却                   | Theia の `β+1` はその出力空間版と解釈可能                                     |
| FedEMA (2022)                                                             | 乖離度で減衰率を動的化                         | 固定 `decay^age` の自然な拡張                                                 |
| FedCurv (2019) / FOT (ICLR 2024) / FedProTIP (2509.21606)                 | Fisher / 直交部分空間で忘却防止                | b/d に進むときの干渉制御                                                      |
| FedAvg / FedLoRA / FedEx-LoRA / Fed-SB                                    | A/B を平均して単一 global adapter              | **冲突**。Theia は expert を分離保持し reliability で意図的にバイアスを掛ける |

**核心的な違い**: FedAvg は「全員の更新を足して 1 モデルに収束」、
Theia は「複数 expert を共存させ、host の決定を事後確率にフィードバックして発言力を再配分」。
Theia に持つのは**再生可能性**であって最適性保証ではない。

---

## 5. 実装ロードマップ

### P0 — 信号の実体化（最初の一手）

1. **T1（完了）**: node 0.11.7 が Theia delta に 32 個の `tokenProbs` / `ops[].tokenProbs` を付与
2. **reliability store port**: `createEnsemble(..., {reliability})` に注入／書き戻し
   - スコープは `conversationId` または expert 単位の global
   - `__proto__` 安全、`MAX_OBSERVATIONS` 維持、previous snapshot でロールバック
3. **テレメトリ**: `RoundStats` / `CommitRecord` をログ化
   - Brier / ECE / commit precision / churn / stalled / TTFT の学習前ベースライン
4. **gate のオフライン探索**: ログ再生で margin/minSupport/minRounds/decay/maxWeight を探索
   - **ホットパスでは更新しない**（`reduceRound` の純粋性・再生性を守る）

### P1 — host 適応

5. 時間減衰付き階層 Beta（global ⊕ domain）、`stability` フックへの適合度注入
6. canary / 固定 control 群、設定バージョン管理

### P2 — モデル更新（実 pin と RQ3 の後）

7. 受理 delta から (prompt, 勝者 text, weight) を抽出（reliability≥τ, margin≥m, support≥2）
8. オフライン再 SFT / ES 更新 → 新 revision の GGUF → SHA pin → canary 配布
9. **expert id を変えるか reliability をリセット**するかを明示決定（古い較正の誤適用を防ぐ）

### P3 — federated pilot（RQ6 決定後）

10. 共通アンカー差分 + FedProx + clip/DP、2 ノード pilot

---

## 6. ゲート / 完了条件

- [ ] 同一 delta 列の再生が学習注入後も一致（T3）
- [x] `tokenProbs.length === op token 数`（T1 — node 0.11.7 と Theia 側テストで検証）
- [ ] ECE が学習前より悪化しない
- [ ] canary の commit 生存率が control より改善
- [ ] 新 adapter pin が旧 pin と即ロールバック可能
- [ ] 学習データにユーザ prompt が含まれる旨の opt-in / 保持期間を文書化
