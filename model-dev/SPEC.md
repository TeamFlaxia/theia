# Theia model-dev — 確定仕様 (v1)

Qwen の小型 AutoRegressive モデルを dLLM（BD3LM）へ変換し、SFT して、Crowd が読める
GGUF として pin するまでの仕様。**モデル選択・品質比較は扱わない**（ユーザー方針）。
扱うのは変換／学習／書き出し／検証の工学条件だけ。

## 1. パイプライン

| #   | 段     | 入力                    | 出力                           | 実体                                                |
| --- | ------ | ----------------------- | ------------------------------ | --------------------------------------------------- |
| 1   | AR→A2D | `Qwen3-<small>` (HF)    | `a2d-qwen3` checkpoint         | `dllm/pipelines/a2d/convert.py`                     |
| 2   | SFT    | A2D checkpoint + データ | **`.models/sft/<id>`**         | `examples/a2d/bd3lm/sft.py`                         |
| 3   | GGUF   | **SFT 出力**            | `qwen3-dllm` GGUF              | `../friedflaxia/tools/convert_dllm.py --quant q4_0` |
| 4   | pin    | GGUF + SHA-256          | Crowd 配置可能                 | `model-manifest.json` + SDK id + Coordinator warm   |
| 5   | 配線   | pin                     | denoise fan-out + host reducer | Theia `EnsembleInference`                           |

`llama-quantize` は**使わない**（`qwen3-dllm` は llama.cpp 標準 arch ではなく、
変換スクリプトが量子化済みテンソルを直接書く 1 段階方式）。

## 2. モデル I/F（実行系が要求する値）

| 項目                   | 値                                                                                 | 根拠                                   |
| ---------------------- | ---------------------------------------------------------------------------------- | -------------------------------------- |
| `general.architecture` | `qwen3-dllm`                                                                       | `friedflaxia_wasm` / `lib.rs`          |
| LoRA adapter arch      | `qwen3-dllm-lora`                                                                  | `models/lora.rs`                       |
| 生成可能な量子化       | `q4_0` / `q8_0`                                                                    | `convert_dllm.py --quant` の choices   |
| デコード可能な量子化   | `q4_0` / `q4_1` / `q6_k` / `q8_0`                                                  | `quant/` にカーネルあり                |
| 非対応                 | `q5_0` / `q4_k` / `iq*` / `f16` 重み                                               | Forward 時に `unsupported tensor type` |
| block size             | **32**                                                                             | `THEIA_BLOCK_SIZE = 32`                |
| context                | **512**                                                                            | `THEIA_MAX_CONTEXT_TOKENS = 512`       |
| tokenizer              | `tokenizer.ggml.model = qwen3`（BPE）、`<\|mask\|>` id 151669                      | `bpe.rs` / `tokenizer.rs`              |
| 特殊トークン           | `<\|im_start\|>` 151644 / `<\|im_end\|>` 151645 / bos·pad `<\|endoftext\|>` 151643 | `tokenizer_config.json`                |
| attention.key_length   | **128 を明示**（省略すると 64 が黙って使われる）                                   | `dllm.rs:54-67`                        |
| output.weight          | `tie_word_embeddings=true` なら書かない                                            | `convert_dllm.py:186-189`              |
| chat_template          | `convert_dllm.py` は書かない（任意）。Theia は自前構築                             | 同スクリプト                           |

GGUF メタデータは **architecture 前置き**: `qwen3-dllm.block_count` 等。
tokenizer キーは非前置き: `tokenizer.ggml.*`。

## 3. 学習レシピ（Tiny-A2D、§4.2.2）

- SFT のみ（continual pretraining なし）
- response-only loss（`labels[:prompt_len] = -100`）
- `loss_weight_type = scheduler`、`w(t) = -α'(t)/(1-α(t)+1e-6)`、`α(t)=1-t`、`time_epsilon=1e-3`
- `loss_norm_type = token`
- `right_shift_logits = false`（論文 Fig.1(d) の trick は Tiny-A2D では性能低下のため不使用）
- `max_length = 512`、`block_size = 32`、`AppendEOSBlockWrapper`
  - block 境界 EOS は**学習対象**、バッチ残りパッドは `-100`
- lr `1e-4` / cosine / warmup 0.1 / 10 epochs / global batch 2048 / bf16
- attention backend は `sdpa` または `flex_attention` のみ

> `lr 1e-4 / 10 epochs / 64×A100` は §4.2.2 Tiny-A2D。
> `LoRA r=128 α=256 wd=0.1 / 20 epochs / seq4096` は §4.1 の別実験。混同しない。

## 4. サイズ上限（1GB 以下）

- hard cap: **1 GiB**（`runtime.maxBytes`）、target: **0.35〜0.85 GiB**（Q4_0 なら 0.6B〜1.5B 級）
- 理由: ロード時に JS ヒープ 1GB + wasm 線形メモリ 1GB のピーク、
  ダウンロード 120 秒（≈8.3 MB/s 必要）、manifest `maxBytes` の引き上げが必要。
- pin 更新は 6 箇所を同一変更セットで:
  `model-manifest.json` / `dllm.ts` の modelId·dtype / SDK id / Coordinator warm / docs / tests。

## 5. 検証ゲート

> **現状**: 以下はゲートの「定義」であり、既定の CLI は定義の存在と JSON スキーマ
> （spec / artifact）のみを検査する。C/T/G のうち実計測が必要なもの（loss、ECE、
> GGUF ロードなど）はまだ実行されない。
> **G0 のみ例外**: `model.json` / `artifact.json` と `adapters.json` は実 pin に
> 差し替えており、`--verify-download` を付けると HF から実ファイルを取得して
> SHA-256 / サイズを照合する（`npm run validate:base` / `validate:adapters -- --verify-download`）。

### 変換直後 (C)

- C1 forward loss が有限、`maskable_mask` 外は 0
- C2 `p_mask = 1-α(t)`、Linear で `p_mask=t`、`w≈1/t`
- C3 BD3LM は現在ブロック内のみ、履歴 clean、block=32
- C4 同一 prompt で top-1 がレシピどおり（`right_shift` の off-by-one に注意）
- C5 双方向性（`test_invariance_a2d` / `test_bd3lm`）
- C6 confidence の ECE ≲ 0.05（運用目安）
- C7 EOS / mask token の扱い

### Theia 契約 (T)

- T1 `tokenProbs.length === op.text の token 数`（現在 node が未付与 → 実装対象）
- T2 `geomean ≥ confidence` なら自己申告採用
- T3 同一 snapshot で決定的（`id` は `randomUUID()` なので除外）
- T4 `baseVersion` / `round` が host スタンプと一致
- T5 expert と `loraExpert()` が一致
- T6 node delta が `isTheiaDelta` を通る

### GGUF 後 (G)

- G0 pin の SHA-256 / サイズ一致
- G1 `architecture()` 期待値、`tensor_count() > 0`
- G2 **`token_id('<|mask|>') === 151669`**（`new Model()` は tokenizer エラーを飲み込むため必須）
- G3 `denoise_topk` が `[positions][topK]` row-major、finite・単調
- G4 `denoise_step` の full logits top-8 と一致、同一呼び出しがビット単位で同一
- G5 HF bf16 参照との top-1 一致（運用目安 ≥95%）
- G6 EOS 後処理

## 6. 未実装（backend 側の既知の限界）

- dLLM の KV / block cache、`DllmSession`（PLaMO 側は実装済みだが dLLM に未流用）
- SDAR self-conditioning、PyTorch 参照との logit parity
- sampling / ensemble（host 側の責務）
