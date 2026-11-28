# RQ1–RQ4 — モデル成果物の生成計画

## 目的

`THEIA_LORA_ADAPTERS` に設定できる **実 pin** を 3 つ（code / math / chat）作る。
モデル品質の比較はしない。必要なのは「実行系が受け付ける形式と検証可能なハッシュ」。

## 前提条件の確認（最初に 30 分）

- [ ] `FriedFlaxia/tools/convert_dllm.py` の argparse を実読（`model_dir`, `out`, `--quant q4_0|q8_0`, `--name` のみ）
- [ ] `friedflaxia_wasm.d.ts` の `static withLora(baseBytes, loraBytes)` と `loraExpert()`
- [ ] Rust `models/lora.rs` が要求する GGUF キー: `general.architecture=qwen3-dllm-lora`, `rank`, `alpha`, `expert`, `lora_a` / `lora_b` テンソル
- [ ] 既存の LoRA→GGUF コンバータの有無を workspace 全体で grep（無ければ RQ3 で実装）

## RQ1 — base GGUF

1. Qwen 小型 AR を 1 つ選ぶ（量子化後 ≤1 GiB、既存 pin は 0.6B Q4_0 ≈ 342 MB）
2. `python3 dllm/pipelines/a2d/convert.py --model_name_or_path <repo> --revision <40hex> --output_dir .models/a2d/<id>`
   - `missing:` / `unexpected:` が空であることを記録
3. SFT: `accelerate launch examples/a2d/bd3lm/sft.py --block_size 32 --max_length 512 --num_train_epochs 10 --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.1 --bf16`
   - response-only loss、`<|mask|>` id 151669、`padding_side=right` を確認
4. `python3 ../friedflaxia/tools/convert_dllm.py .models/sft/<id> artifacts/<id>-q4_0.gguf --quant q4_0 --name <id>`
5. 検証: `architecture()` = `qwen3-dllm`、`token_id('<|mask|>')` = 151669、`denoise_topk` 形状
6. SHA-256 と実バイト数を記録

## RQ2 — LoRA expert 学習

| 項目           | 出発点                                                               |
| -------------- | -------------------------------------------------------------------- |
| 手法           | PEFT LoRA、base は RQ1 の SFT モデル                                 |
| r / alpha      | 32 / 64（比率 2）                                                    |
| target_modules | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`            |
| expert id      | `code` / `math` / `chat`（小文字・ハイフンのみ、≤51 文字）           |
| データ         | expert ごとの SFT セット（自前で準備）                               |
| 出力           | HF adapter safetensors（`adapter_config.json` に `expert` を載せる） |

**ゲート**: 学習後に base + adapter で denoise が動き、`loraExpert()` が期待 id を返すこと。

## RQ3 — LoRA → GGUF（未解決・要調査）

- 既存コンバータが無い場合、以下を実装するか外部ツールを選定する:
  - `qwen3-dllm-lora` GGUF のメタデータ: `general.architecture`, `rank`, `alpha`, `expert`
  - テンソル: `lora_a` / `lora_b` の canonical 名、7 module × N layer
  - `Model.withLora` が `loraExpert() === expert` を返すこと
- **決定事項**: コンバータを FriedFlaxia 側に置くか Theia `model-dev/` に置くか

## RQ4 — pin の配布

1. 不変 URL（revison 固定の `/resolve/<40hex>/`）に base + 3 adapter を配置
2. `sha256sum` と `stat -c %s` を記録
3. `model-dev/artifact.json` は実値へ置換済み（`fd3fb197…` / SHA `0f13278b…` /
   342,059,424 bytes）。`npm run validate:base` が実ファイル照合を行う。
4. Node 設定例を作成:

   ```json
   {
     "code": {"url":"https://…","sha256":"…","maxBytes":…,"revision":"…"},
     "math": {…},
     "chat": {…}
   }
   ```
5. `npm run validate:spec` と `check.mjs --contract --artifact` を通す
6. 実 GGUF で G0（SHA 実ファイル照合）を初めて成立させる

## 成果物チェックリスト

- [x] base GGUF（Q4_0、342 MB、SHA 付き、Crowd `model-manifest.json` に実 pin 済み）
- [x] 3 つの LoRA GGUF（`qwen3-dllm-lora`、expert id 一致、**決定的シード／要学習**）
- [x] LoRA→GGUF 変換手順（RQ3: FriedFlaxia Rust `Writer` + `make_lora` CLI）
- [x] `THEIA_LORA_ADAPTERS` の公式 example（`model-dev/adapters.json`）
- [x] `model-dev/adapters.json` 実 pin（HF immutable revision）
- [x] `G0` の実ファイル照合（`npm run validate:adapters -- --verify-download`）
- [ ] **学習済み** expert adapter（内部テスト用シードの差し替え）
