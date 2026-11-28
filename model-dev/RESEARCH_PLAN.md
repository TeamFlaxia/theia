# Theia 実分散推論 — Research Plan

**状態**: コード配線は完成。未解決は「実モデル成果物」と「実機 E2E」。
**目的**: 複数 expert が同じ canvas に提案し、host が決定的に reduce する経路を
実モデル・実ノードで成立させ、go/no-go を判断できる状態にする。

---

## 1. 前提と現状

| 層                            | 状態     | 根拠                                                                                                      |
| ----------------------------- | -------- | --------------------------------------------------------------------------------------------------------- |
| Theia host reducer            | 実装済み | `src/lib/adapters/crowd/ensemble-inference.ts`                                                            |
| Crowd denoise executor        | 実装済み | `flaxia-crowd/packages/node/src/workloads/friedflaxia/theia.ts`                                           |
| LoRA ローダ (`withLora`)      | 実装済み | `.../friedflaxia/dllm.ts`                                                                                 |
| Expert capability routing     | 実装済み | `packages/worker/src/worker/Coordinator.ts`                                                               |
| WS subscribe                  | 実装済み | `src/lib/adapters/crowd/subscribe.ts`                                                                     |
| **LoRA GGUF 成果物**          | 実装済み | 内部テスト用シード 3 個（Rust Writer / `make_lora` CLI）。要学習                                          |
| **実 pin (URL/SHA/maxBytes)** | 実装済み | `model-dev/adapters.json`（HF immutable revision、`validate:adapters -- --verify-download` で G0 実照合） |
| **2 ノード以上での E2E**      | **未**   | 全テストがモック                                                                                          |
| **中央オーケストレータ回避**  | **未**   | submit / 配置は中央                                                                                       |

---

## 2. 研究課題 (RQ)

| ID   | 問い                                                                                         | 成果物                                              | 優先度               |
| ---- | -------------------------------------------------------------------------------------------- | --------------------------------------------------- | -------------------- |
| RQ1  | どの Qwen 小型 AR を BD3LM に変換し、1 GiB 以内の Q4_0 GGUF にするか                         | base GGUF + config + tokenizer                      | P0                   |
| RQ2  | 共有 base に対する LoRA expert (code/math/chat) をどう学習するか                             | adapter safetensors ×3                              | P0                   |
| RQ3  | LoRA adapter を `qwen3-dllm-lora` GGUF に変換する手段はあるか／必要ならどう作るか            | 変換手順 or 新規コンバータ                          | P0                   |
| RQ4  | 実 pin をどう生成・配布・検証するか                                                          | `THEIA_LORA_ADAPTERS` の実例 + `artifact.json`      | P0                   |
| RQ5  | 2 ノード + 2 expert で fan-out→reduce→commit を実機で通せるか                                | cross-repo E2E ログ + 収束データ                    | P0                   |
| RQ6  | 中央オーケストレータをホットパスから外すには何が必要か                                       | 設計比較表 + 決定                                   | P1                   |
| RQ7  | 実統計 (confidence / latency / node id) を meta に反映するには                               | result スキーマ拡張                                 | P2                   |
| RQ8  | commit 生存という自己教師信号をどう永続化・学習に使うか                                      | reliability store + テレメトリ + オフライン評価器   | P0（継続学習の起点） |
| RQ9  | オフタイムでcommit 実績から特化 LoRA を徐々に作るには                                        | オフライン adapter ファクトリ（推論中は更新しない） | P1                   |
| RQ9b | arXiv:2509.24372 の Evolution Strategies を**オフライン** LoRA 更新に使えるか                | ES を推論ではなく学習バッチ側で使う設計             | P2                   |
| RQ10 | Federated LoRA 系（FedWeIT / AF-FCL / UWA / FedEMA 等）の何を流用し、何が Theia と冲突するか | 比較表 + 採用決定                                   | P1                   |

> **継続学習の結論（調査済み）**: 最初に更新すべきはモデル重みではなく
> **host 側の reliability / gate**。現状の Beta 事後はリクエスト内だけで破棄され、
> `RoundStats` も未活用。まず信号を永続化し、学習前ベースラインを測る。
> 詳細: `research/04-continual-learning.md`

---

## 3. フェーズ

### Phase A — モデル成果物の確定（RQ1–RQ4）

**入力**: Qwen 小型 AR checkpoint、SFT データ、学習環境
**出力**: base GGUF + 3 つの LoRA GGUF + 実 pin

| Step | 内容                                                               | ゲート                                                     |
| ---- | ------------------------------------------------------------------ | ---------------------------------------------------------- |
| A1   | `dllm/pipelines/a2d/convert.py` で AR→A2D 変換                     | `missing/unexpected` が空                                  |
| A2   | `examples/a2d/bd3lm/sft.py` で SFT（block32/seq512/response-only） | loss 有限、C1–C7                                           |
| A3   | LoRA expert を学習（r=32, α=64, target=attention+ffn）             | adapter が base に適用可能                                 |
| A4   | base / adapter を GGUF 化（`--quant q4_0`）                        | `general.architecture` が `qwen3-dllm` / `qwen3-dllm-lora` |
| A5   | `token_id('<\|mask\|>')===151669` を実 GGUF で確認                 | G2                                                         |
| A6   | 不変 URL に配置し SHA-256 / サイズを pin 化                        | `validateArtifact` + `validatePinned` pass                 |

**詳細**: `research/01-model-artifacts.md`

### Phase B — 実機 E2E（RQ5）

**入力**: Phase A の pin、2 台以上のノード、Theia host
**出力**: 複数 expert の commit ログ、レイテンシ、決定性の証跡

| Step | 内容                                                      | ゲート                             |
| ---- | --------------------------------------------------------- | ---------------------------------- |
| B1   | Node に `THEIA_LORA_ADAPTERS` を設定し register を確認    | `theia-expert-*` capability が載る |
| B2   | Theia を `THEIA_ENSEMBLE=1` + `SEND_EXPERT=1` で起動      | health `degraded:false`            |
| B3   | 同一 canvas version に 2 expert が delta を返すことを確認 | `stats.received >= 2`              |
| B4   | commit が span 順にストリームされる                       | 期待テキスト一致                   |
| B5   | 同一入力で 2 回再生し canvas が一致                       | 決定性                             |
| B6   | 片 expert 停止時に他 expert で継続                        | allSettled の実証                  |

**詳細**: `research/02-multinode-e2e.md`

### Phase C — 中央バイパス（RQ6）

**入力**: Phase B の E2E 環境
**出力**: ノード→クライアント直接ストリーミングの設計決定

候補を比較: (a) 短期 subscribeToken をブラウザへ渡し WS 直接接続、
(b) Durable Object pub/sub、(c) WebRTC data channel、(d) callbackUrl webhook。

**詳細**: `research/03-central-bypass.md`

### Phase D — オフタイム学習（RQ8–RQ10）

**設計原則**: 推論パスではモデルを作らない・更新しない。学習はすべてオフタイムの別ジョブで行い、
成果物を**新しい pin として公開 → canary → 差し替え**する。

| Step | 内容                                                                          | ゲート                            |
| ---- | ----------------------------------------------------------------------------- | --------------------------------- |
| D1   | `tokenProbs` を node が付与（T1/T2 を実計測）                                 | geomean/coverage の不変条件       |
| D2   | reliability を永続化し、リクエスト間で注入／書き戻し                          | 再生一致（T3）が壊れないこと      |
| D3   | `RoundStats` / `CommitRecord` をログ化し Brier / ECE / churn / stalled を計測 | 学習前ベースライン固定            |
| D4   | **commit 実績から SFT データを生成**（オフライン）                            | 信頼度 ≥τ / support ≥2 / 重複除去 |
| D5   | 特化 LoRA を**オフタイムで段階的に学習** → GGUF → 新 pin                      | G0–G6 + 元ドメイン回帰            |
| D6   | canary 配置 → 本番 pin 差し替え（旧 pin 即ロールバック可）                    | 生存率 / churn / ECE が悪化しない |
| D7   | ES / Federated LoRA の流用は**学習ジョブ側**で検討                            | 推論パスを一切変更しない          |

**詳細**: `research/04-continual-learning.md` と `research/06-offline-adapter-factory.md`

### Phase E — 受入れ判定（RQ7 + 全体）

**詳細**: `research/05-acceptance.md`

---

## 4. 決定ログ（記入用）

| 日付 | 決定 | 根拠 | 担当 |
| ---- | ---- | ---- | ---- |
| —    | —    | —    | —    |

## 5. 現在のブロッカー

1. **学習済み LoRA が無い** — RQ3（GGUF 生成）は Rust Writer + `make_lora` CLI で解決済み。
   公開 pin は決定的シードであり、品質評価には実学習 adapter への差し替えが必要。
2. **実ノード E2E が無い** — Phase B は実学習 adapter と 2 ノード環境に依存。
3. **中央バイパス未決定** — RQ6（案 A/B/C/D）。

> このプランは「コードを書く」ためのものではない。
> **モデル成果物と実機検証を生成するための調査計画**である。
