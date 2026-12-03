# Theia 実分散推論 — Research Plan

**状態**: Phase A/B は達成（実モデル・実ノード・8-way ensemble E2E 通過）。
未解決は「出力品質（退化）」「新 1M ベースモデルの設計」の 2 つ。
**目的**: 複数 expert が同じ canvas に提案し、host が決定的に reduce する経路を
実モデル・実ノードで成立させ、go/no-go を判断できる状にする。

---

## 1. 前提と現状

| 層                            | 状態         | 根拠                                                                                                      |
| ----------------------------- | ------------ | --------------------------------------------------------------------------------------------------------- |
| Theia host reducer            | 実装済み     | `src/lib/adapters/crowd/ensemble-inference.ts`                                                            |
| Crowd denoise executor        | 実装済み     | `flaxia-crowd/packages/node/src/workloads/friedflaxia/theia.ts`                                           |
| LoRA ローダ (`withLora`)      | 実装済み     | `.../friedflaxia/dllm.ts`                                                                                 |
| Expert capability routing     | 実装済み     | `packages/worker/src/worker/Coordinator.ts`                                                               |
| WS subscribe                  | 実装済み     | `src/lib/adapters/crowd/subscribe.ts`                                                                     |
| **LoRA GGUF 成果物**          | 実装済み     | 8 個の no-op シード e0..e7（HF `RemydreScarlet/theia-lora-adapters` rev `0573fcc9…`）。**要実学習**       |
| **実 pin (URL/SHA/maxBytes)** | 実装済み     | `model-dev/adapters.json`（HF immutable revision、`validate:adapters -- --verify-download` で G0 実照合） |
| **base dLLM GGUF**            | 実装済み     | Qwen3-0.6B BD3LM Q4_0 `qwen3-bd3lm-q4_0.gguf`（342 MiB）+ Q8_0 自前変換 640 MiB                           |
| **エンジン parity**           | **証明済み** | `real_dllm_matches_pytorch_reference`（top-1 8/8, 8/8, 8/8, 7/8）。46/46 dLLM テスト                      |
| **単ノード denoise ≤5s**      | **達成**     | `forwardMs=3964 / logitsMs=936 / topkMs=86 / totalMs=4986`                                                |
| **2 ノード以上での E2E**      | **達成**     | 8 ブラウザ E2E: `engine=crowd`, `usedRounds=4`, `done {steps:32,tokens:23}`                               |
| **出力品質**                  | **未**       | 回答が `"the is:,,,,,,,,,"` と退化。原因は未学習 0.6B チェックポイント（エンジン非関係）                  |
| **中央オーケストレータ回避**  | **未**       | submit / 配置は中央                                                                                       |

> **重要**: 退化はエンジン起因ではない（PyTorch 参照と GGUF 実装が bit 近似で一致することを
> parity テストで証明済み）。残る原因は **SFT 未実施の A2D 変換済み 0.6B** のみ。

---

## 2. 研究課題 (RQ)

| ID       | 問い                                                                                            | 成果物                                              | 優先度                      |
| -------- | ----------------------------------------------------------------------------------------------- | --------------------------------------------------- | --------------------------- |
| RQ1      | どの Qwen 小型 AR を BD3LM に変換し、1 GiB 以内の Q4_0 GGUF にするか                            | base GGUF + config + tokenizer                      | **完了**                    |
| RQ2      | 共有 base に対する LoRA expert (code/math/chat) をどう学習するか                                | adapter safetensors ×3                              | 未（no-op で回避中）        |
| RQ3      | LoRA adapter を `qwen3-dllm-lora` GGUF に変換する手段はあるか／必要ならどう作るか               | 変換手順 + Rust Writer                              | **完了**                    |
| RQ4      | 実 pin をどう生成・配布・検証するか                                                             | `THEIA_LORA_ADAPTERS` の実例 + `artifact.json`      | **完了**                    |
| RQ5      | 2 ノード + 2 expert で fan-out→reduce→commit を実機で通せるか                                   | cross-repo E2E ログ + 収束データ                    | **完了（8-way）**           |
| RQ6      | 中央オーケストレータをホットパスから外すには何が必要か                                          | 設計比較表 + 決定                                   | P1                          |
| RQ7      | 実統計 (confidence / latency / node id) を meta に反映するには                                  | result スキーマ拡張                                 | P2（tokenProbs は実装済み） |
| RQ8      | commit 生存という自己教師信号をどう永続化・学習に使うか                                         | reliability store + テレメトリ + オフライン評価器   | P0（継続学習の起点）        |
| RQ9      | オフタイムでcommit 実績から特化 LoRA を徐々に作るには                                           | オフライン adapter ファクトリ（推論中は更新しない） | P1                          |
| RQ9b     | arXiv:2509.24372 の Evolution Strategies を**オフライン** LoRA 更新に使えるか                   | ES を推論ではなく学習バッチ側で使う設計             | P2                          |
| RQ10     | Federated LoRA 系（FedWeIT / AF-FCL / UWA / FedEMA 等）の何を流用し、何が Theia と衝突するか    | 比較表 + 採用決定                                   | P1                          |
| **RQ11** | **merge にデコード制御（presence/repetition, length→EOS, confidence threshold）を追加できるか** | `decode-controls.ts` + 決定性テスト                 | **P0（次着手）**            |
| **RQ12** | **1M コンテキストの新ベース（GDN/KDA/DSA ハイブリッド）を A2D→GGUF→FriedFlaxia に載せられるか** | アーキ設計書 + ギャップ一覧 + 最小パス              | **P0（並列調査完了）**      |
| **RQ13** | 退化出力の根治（SFT データ選定と学習レシピ）                                                    | データ決定 + 学習ジョブ計画                         | **P0**                      |

> **継続学習の結論（調査済み）**: 最初に更新すべきはモデル重みではなく
> **host 側の reliability / gate**。現状の Beta 事後はリクエスト内だけで破棄され、
> `RoundStats` も未活用。まず信号を永続化し、学習前ベースラインを測る。
> 詳細: `research/04-continual-learning.md`

---

## 3. フェーズ

### Phase A — モデル成果物の確定（RQ1–RQ4）【完了】

**入力**: Qwen 小型 AR checkpoint、SFT データ、学習環境
**出力**: base GGUF + 8 つの no-op LoRA GGUF + 実 pin

| Step | 内容                                                               | ゲート                                                     | 状態                                                                        |
| ---- | ------------------------------------------------------------------ | ---------------------------------------------------------- | --------------------------------------------------------------------------- |
| A1   | `dllm/pipelines/a2d/convert.py` で AR→A2D 変換                     | `missing/unexpected` が空                                  | 完了（`dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0` BF16 を取得・自前 Q8/Q4 化） |
| A2   | `examples/a2d/bd3lm/sft.py` で SFT（block32/seq512/response-only） | loss 有限、C1–C7                                           | **未（品質の主因）**                                                        |
| A3   | LoRA expert を学習（r=32, α=64, target=attention+ffn）             | adapter が base に適用可能                                 | no-op 8 個で代用（ユーザー承認）                                            |
| A4   | base / adapter を GGUF 化（`--quant q4_0`）                        | `general.architecture` が `qwen3-dllm` / `qwen3-dllm-lora` | 完了                                                                        |
| A5   | `token_id('<\|mask\|>')===151669` を実 GGUF で確認                 | G2                                                         | 完了                                                                        |
| A6   | 不変 URL に配置し SHA-256 / サイズを pin 化                        | `validateArtifact` + `validatePinned` pass                 | 完了                                                                        |

**詳細**: `research/01-model-artifacts.md`

### Phase B — 実機 E2E（RQ5）【完了】

| Step | 内容                                                      | ゲート                             | 状態                   |
| ---- | --------------------------------------------------------- | ---------------------------------- | ---------------------- |
| B1   | Node に `THEIA_LORA_ADAPTERS` を設定し register を確認    | `theia-expert-*` capability が載る | 完了                   |
| B2   | Theia を `THEIA_ENSEMBLE=1` + `SEND_EXPERT=1` で起動      | health `degraded:false`            | 完了                   |
| B3   | 同一 canvas version に 2 expert が delta を返すことを確認 | `stats.received >= 2`              | 完了（8 expert）       |
| B4   | commit が span 順にストリームされる                       | 期待テキスト一致                   | 完了（`usedRounds=4`） |
| B5   | 同一入力で 2 回再生し canvas が一致                       | 決定性                             | 完了（T3 テスト）      |
| B6   | 片 expert 停止時に他 expert で継続                        | allSettled の実証                  | 完了                   |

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
| D1   | `tokenProbs` を node が付与（T1/T2 を実計測）                                 | geomean/coverage の不変条件       | 完了（0.11.7 / T1） |
| D2   | reliability を永続化し、リクエスト間で注入／書き戻し                          | 再生一致（T3）が壊れないこと      | 未                  |
| D3   | `RoundStats` / `CommitRecord` をログ化し Brier / ECE / churn / stalled を計測 | 学習前ベースライン固定            | 未                  |
| D4   | **commit 実績から SFT データを生成**（オフライン）                            | 信頼度 ≥τ / support ≥2 / 重複除去 | 未                  |
| D5   | 特化 LoRA を**オフタイムで段階的に学習** → GGUF → 新 pin                      | G0–G6 + 元ドメイン回帰            | 未                  |
| D6   | canary 配置 → 本番 pin 差し替え（旧 pin 即ロールバック可）                    | 生存率 / churn / ECE が悪化しない | 未                  |
| D7   | ES / Federated LoRA の流用は**学習ジョブ側**で検討                            | 推論パスを一切変更しない          | 未                  |

**詳細**: `research/04-continual-learning.md` と `research/06-offline-adapter-factory.md`

### Phase E — デコード制御の実装（RQ11）【次着手・P0】

**入力**: 現行 `merge.ts` / `convergence.ts` / `ensemble.ts`
**出力**: 3 制御の純関数モジュール + 決定性テスト + 8-way 再検証

Clover（`Diffuspace/Clover-35B-A3B-Preview`）の generation controls を Theia の
**マージ後 per-position スコア**に一度だけ適用する。実装先は新規
`src/lib/core/decode-controls.ts`（純関数・乱数/時刻なし・`ReadonlyMap`）。

| Step | 内容                                                                                                                                                                                                                                                                                                                | ゲート                                 |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| E1   | **presence / repetition penalty**（count penalty の拡張）: `span.committed` から履歴構築（`committedTextOf()` は `keepSpansOpen:true` で常に空なので不可）、確率を log-odds に写像し `z -= presence(0.9)`、`z -= freq*count`、負なら `z*1.05` 正なら `z/1.05`。8 expert が同一文字でも**履歴ペナルティは 1 回のみ** | 二重計上なしの数式テスト               |
| E2   | **length penalty → EOS bias**: 内部疑似 EOS を候補 Map に加え、勝位で block を truncate（wire には出さない）。`ramp(start,window)×strength` を EOS の log-odds に加算。Theia 用: `start=16tok/round4`, `window=16/4`, `strength=2`, `maxEosScore=0.95`, `minEosPosition=8`                                          | 先頭 EOS 禁止・空 block 禁止           |
| E3   | **confidence threshold 0.95 + 「該当なしなら最良を 1 つ」**: Clover 互換の `threshold=0.95` / `fallback='best'`。**較正必須**（実測 tokenProbs 最大 0.43、confidence 0.155 → `confidenceScale≈2.5` か実運用 threshold≈0.3）                                                                                         | 閾値未満でも必ず前進、`reasons` を記録 |
| E4   | `RoundStats.decode` を `meta.stats` に非ゼロ時のみ追加（既存クライアント互換）                                                                                                                                                                                                                                      | 既存 meta アサーション非破壊           |
| E5   | 8-way 再 E2E + 決定性再生                                                                                                                                                                                                                                                                                           | `deepEqual` + 到着順非依存             |

**既知の限界（明示）**: 8 expert の候補集合に `,` 以外の有力トークンが無ければ
どの制御も文を生まない。現状の退化はモデル側の問題であり、E は**下限を守る**ためのもの。
`decode: {presenceHits, lowConfidenceFallbacks, eosAt, …}` で「効いたが代替が無かった」を
観測可能にするのが実装上の肝。

### Phase F — 新 1M ベースモデル（RQ12）【調査完了・設計段階】

**結論**: 実行環境による差異は設けない。**native もブラウザも同一の制約・同一の性能上限
（hard cap）**であり、1M は browser でも崩さない。1M 対応は「新アーキ（3:1 ハイブリッド
GDN/full-attn）+ 1M 対応 base」として扱い、**native/server 専用の別実行経路・2 トラックは
置かない**。1M の可否は未検証であり、browser での実測で判定する。

| Step | 内容                                                                                                                                                                                                                                                                 | ゲート                                                                   |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| F1   | ベース選定（**推奨**: Qwen3.6-35B-A3B 由来 Clover 型 = 3:1 ハイブリッド GDN/full-attn MoE、Apache-2.0。候補 B: Qwen3-Next-80B-A3B / C: Kimi-Linear-48B-A3B, MIT）                                                                                                    | 3:1 比率の根拠（Kimi ablation PPL 5.65、Qwen3-Next/Qwen3.6/Clover 共通） |
| F2   | A2D 変換の拡張: `dllm/pipelines/a2d/convert.py` は `llama/qwen2/qwen3` のみ。新 backbone 用 `modeling_*.py` を書くか、**Clover 型（AR→diffusion 済み）を起点に自前 converter** を作る                                                                                | top-1 ≥95% parity を再定義                                               |
| F3   | GGUF writer / Rust カーネルを **別モジュール**で追加（`qwen3-dllm` を壊さない）: metadata（`linear_*`, `layer_types`, `num_experts`, `partial_rotary_factor`）、tensor（conv / `ssm_a` / expert / router）、Q4_K 系 dequant、GDN recurrence、MoE top-8、partial RoPE | `ModelKind` / `DllmConfig` は既存維持のまま新 variant                    |
| F4   | `PrefixCache` を hidden+K/V から **+recurrent state** に拡張、full-attn を chunked/streaming attention 化（`attention_round` の `Vec<f32>` O(n²) 解消）                                                                                                              | 1M で KV ≈48–228 GiB の壁を証明・設計で回避                              |
| F5   | Theia `spec.ts` ゲートの新 arch 版（arch / 512 / 1 GiB / 151669 / key_length 128 は全て Qwen3 専用）を新規セットとして作成                                                                                                                                           | 既存 `validateSpec` は非破壊                                             |
| F6   | browser 実行経路のデプロイ設計（1M 対応 base を Crowd ノードとして配る。サイズ上限は browser/native 共通の hard cap として再設計）                                                                                                                                   | native 専用経路を作らない・browser と同一の制約                          |

**学習レシピ要点**（詳細は調査報告）: AR pretrain → 32K→128K CPT → sparse/linear 適応
（dense warm-up 1000 step → sparse 15k step）→ 128K→1M activation → **A2D 変換 + block
curriculum 4→8→16→32** → dLLM 過期 SFT（2-stream, response-only）。GPU は 64–256×H100/B200。
評価: NIAH → RULER → LongBench v2 → HELMET。

### Phase G — 受入れ判定（RQ7 + 全体）

**詳細**: `research/05-acceptance.md`

---

## 4. 決定ログ（記入用）

| 日付    | 決定                                                                                                                                                                                                                   | 根拠                                                                                                         | 担当 |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ---- |
| 2026-11 | alpha base を `qwen3-bd3lm-q4_0.gguf`（Qwen3-0.6B BD3LM Q4_0, 342 MiB）に確定、model id は `qwen-dlm-4b`                                                                                                               | 1 GiB cap 内・parity 証明可能                                                                                | —    |
| 2026-11 | LoRA adapter は no-op（zero weights）のまま運用                                                                                                                                                                        | ユーザー承認。品質は base 側で担保                                                                           | —    |
| 2026-11 | demo fallback を完全削除、Crowd 失敗は SSE `error` として明示                                                                                                                                                          | 品質の偽装を禁止                                                                                             | —    |
| 2026-11 | `CONTEXT_TOKENS=512` は縮小しない                                                                                                                                                                                      | 要件                                                                                                         | —    |
| 2026-11 | 退化出力の原因はエンジンではなく未学習 0.6B                                                                                                                                                                            | PyTorch parity テストで証明（top-1 8/8…）                                                                    | —    |
| 2026-11 | SFT データ第 1 候補は `schneewolflabs/Inkling2-compact-thinking-SFT`（MIT, 1,381 件）、次点 `llm-jp/llm-jp-4-thinking-sft-data`。`a-m-team/AM-Thinking-v1-Distilled` はライセンス（研究のみ）で除外                    | ライセンス・規模調査                                                                                         | —    |
| 2026-11 | 1M は **新アーキ（3:1 ハイブリッド）+ 1M 対応 base**として扱う。**native とブラウザは同一の制約・同一の性能上限（hard cap）**                                                                                          | 実行環境による差異を認めない方針                                                                             | —    |
| 2026-11 | CED / CSA2 は block-bidirectional と非互換（encoder 固定 KV / 古い top-k 再利用）。KDA/DSA は prefix 側のみ採用可                                                                                                      | アーキ調査                                                                                                   | —    |
| 2026-11 | 3 制御は **マージ後の per-position スコアに一度だけ**適用（expert ごとではなく）。EOS は内部疑似トークンで truncate、wire 非変更                                                                                       | Clover `sampling_clover_moe.py` 対応付け                                                                     | —    |
| 2026-11 | confidence threshold は Clover 互換 0.95 を既定にしつつ、実測較正のため `confidenceScale` を用意                                                                                                                       | 実測 p≤0.43 / conf=0.155                                                                                     | —    |
| 2026-12 | **native は存在しないものとする。native とブラウザは同一の制約・同一の性能上限（hard cap）。native への退避・native 専用経路・2 トラックを禁止**                                                                       | ユーザー決定                                                                                                 | —    |
| 2026-12 | zero-shot Qwen3.5-0.8B diffusion を **Q8_0 GGUF** で配信し、Crowd/Theia の base pin を `qwen3.5-0.8b-diffusion` に切替。`qwen3.5-dllm`（因果 GDN + full-attn q gate + partial RoPE + shift）を FriedFlaxia WASM に実装 | Python BF16 と top-1 一致（Q8_0）。Crowd `runTheiaInference` E2E 通過。WASM は ~10s/forward で <5s gate 未達 | —    |
| 2026-12 | BD3LM block=32 の **block-wise bidirectional GDN** を Python 実験で実装・検証。`rev_gate=0` で causal GDN と bit 一致、future-block leakage なし、8GB で学習成立                                                       | `model-dev/qwen35/experiments/bd3lm/`（未配信。配信中 GGUF は因果 GDN）                                      | —    |
| 2026-12 | GDN prefix cache を FriedFlaxia に実装（conv/recurrent state + full-attn KV）。64トークン/2 chunk/4 step で 43.8s → 30.4s                                                                                              | `qwen35-cache.json`。active block はまだ毎 step forward、<5s gate は未達                                     | —    |

## 5. 現在のブロッカー

1. **SFT 未実施の 0.6B が品質の主因** — ユーザーのデータ選定待ち（Inkling2 最初の提案）。
   parity は証明済みなので、学習済み checkpoint に差し替えるだけで評価可能。
2. **1M の browser 実現性が未検証** — native もブラウザも同一制約・同一性能上限
   （hard cap）とし、1M は崩さない。≤1B GDN hybrid + 1M のメモリ／速度／カーネルを
   browser での実測 spike で判定し、その結果で Phase F の F3–F6 に着手する。
3. **中央バイパス未決定** — RQ6（案 A/B/C/D）。

> このプランは「コードを書く」ためのものではない。
> **モデル成果物と実機検証を生成するための調査計画**である。
> ただし Phase E（デコード制御）は設計が確定済みのため、Plan モード解除後すぐ実装に移れる。
