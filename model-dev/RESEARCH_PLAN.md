# Theia 実分散推論 — Research Plan

**状態**: コード配線は完成。未解決は「実モデル成果物」と「実機 E2E」。
**目的**: 複数 expert が同じ canvas に提案し、host が決定的に reduce する経路を
実モデル・実ノードで成立させ、go/no-go を判断できる状態にする。

---

## 1. 前提と現状

| 層 | 状態 | 根拠 |
|---|---|---|
| Theia host reducer | 実装済み | `src/lib/adapters/crowd/ensemble-inference.ts` |
| Crowd denoise executor | 実装済み | `flaxia-crowd/packages/node/src/workloads/friedflaxia/theia.ts` |
| LoRA ローダ (`withLora`) | 実装済み | `.../friedflaxia/dllm.ts` |
| Expert capability routing | 実装済み | `packages/worker/src/worker/Coordinator.ts` |
| WS subscribe | 実装済み | `src/lib/adapters/crowd/subscribe.ts` |
| **LoRA GGUF 成果物** | **未** | `THEIA_LORA_ADAPTERS` 既定空 |
| **実 pin (URL/SHA/maxBytes)** | **未** | `model-dev/artifact.json` はプレースホルダ |
| **2 ノード以上での E2E** | **未** | 全テストがモック |
| **中央オーケストレータ回避** | **未** | submit / 配置は中央 |

---

## 2. 研究課題 (RQ)

| ID | 問い | 成果物 | 優先度 |
|---|---|---|---|
| RQ1 | どの Qwen 小型 AR を BD3LM に変換し、1 GiB 以内の Q4_0 GGUF にするか | base GGUF + config + tokenizer | P0 |
| RQ2 | 共有 base に対する LoRA expert (code/math/chat) をどう学習するか | adapter safetensors ×3 | P0 |
| RQ3 | LoRA adapter を `qwen3-dllm-lora` GGUF に変換する手段はあるか／必要ならどう作るか | 変換手順 or 新規コンバータ | P0 |
| RQ4 | 実 pin をどう生成・配布・検証するか | `THEIA_LORA_ADAPTERS` の実例 + `artifact.json` | P0 |
| RQ5 | 2 ノード + 2 expert で fan-out→reduce→commit を実機で通せるか | cross-repo E2E ログ + 収束データ | P0 |
| RQ6 | 中央オーケストレータをホットパスから外すには何が必要か | 設計比較表 + 決定 | P1 |
| RQ7 | 実統計 (confidence / latency / node id) を meta に反映するには | result スキーマ拡張 | P2 |

---

## 3. フェーズ

### Phase A — モデル成果物の確定（RQ1–RQ4）

**入力**: Qwen 小型 AR checkpoint、SFT データ、学習環境
**出力**: base GGUF + 3 つの LoRA GGUF + 実 pin

| Step | 内容 | ゲート |
|---|---|---|
| A1 | `dllm/pipelines/a2d/convert.py` で AR→A2D 変換 | `missing/unexpected` が空 |
| A2 | `examples/a2d/bd3lm/sft.py` で SFT（block32/seq512/response-only） | loss 有限、C1–C7 |
| A3 | LoRA expert を学習（r=32, α=64, target=attention+ffn） | adapter が base に適用可能 |
| A4 | base / adapter を GGUF 化（`--quant q4_0`） | `general.architecture` が `qwen3-dllm` / `qwen3-dllm-lora` |
| A5 | `token_id('<\|mask\|>')===151669` を実 GGUF で確認 | G2 |
| A6 | 不変 URL に配置し SHA-256 / サイズを pin 化 | `validateArtifact` + `validatePinned` pass |

**詳細**: `research/01-model-artifacts.md`

### Phase B — 実機 E2E（RQ5）

**入力**: Phase A の pin、2 台以上のノード、Theia host
**出力**: 複数 expert の commit ログ、レイテンシ、決定性の証跡

| Step | 内容 | ゲート |
|---|---|---|
| B1 | Node に `THEIA_LORA_ADAPTERS` を設定し register を確認 | `theia-expert-*` capability が載る |
| B2 | Theia を `THEIA_ENSEMBLE=1` + `SEND_EXPERT=1` で起動 | health `degraded:false` |
| B3 | 同一 canvas version に 2 expert が delta を返すことを確認 | `stats.received >= 2` |
| B4 | commit が span 順にストリームされる | 期待テキスト一致 |
| B5 | 同一入力で 2 回再生し canvas が一致 | 決定性 |
| B6 | 片 expert 停止時に他 expert で継続 | allSettled の実証 |

**詳細**: `research/02-multinode-e2e.md`

### Phase C — 中央バイパス（RQ6）

**入力**: Phase B の E2E 環境
**出力**: ノード→クライアント直接ストリーミングの設計決定

候補を比較: (a) 短期 subscribeToken をブラウザへ渡し WS 直接接続、
(b) Durable Object pub/sub、(c) WebRTC data channel、(d) callbackUrl webhook。

**詳細**: `research/03-central-bypass.md`

### Phase D — 受入れ判定（RQ7 + 全体）

**詳細**: `research/04-acceptance.md`

---

## 4. 決定ログ（記入用）

| 日付 | 決定 | 根拠 | 担当 |
|---|---|---|---|
| — | — | — | — |

## 5. 現在のブロッカー

1. **実 LoRA GGUF が無い** — Phase A が着手可能になるのは、学習済み adapter が用意されてから。
2. **LoRA→GGUF コンバータの所在未確認** — RQ3。FF の `withLora` は受け手側のみ実装済み。
3. **実ノード E2E が無い** — Phase B は Phase A に依存。

> このプランは「コードを書く」ためのものではない。
> **モデル成果物と実機検証を生成するための調査計画**である。
