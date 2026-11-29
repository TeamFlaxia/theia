# Phase E — 受入れ判定

## go / no-go の定義

**go（本格リリース）**: 以下すべてを満たす
- [x] 実 base + 実 LoRA GGUF が存在し、`THEIA_LORA_ADAPTERS` に実 pin が設定されている
  （base は `fd3fb197…`、LoRA は `0573fcc9…` の `theia-e0..e7-zero-f32.gguf`。
  LoRA 重みはゼロの no-op）
- [ ] 2 ノード以上で 2 expert の delta が同じ canvas version に集まり commit する（E2E ログ）
- [ ] 同一入力の 2 回再生が一致（T3）
- [ ] 片 expert 停止でも他 expert で継続（allSettled）
- [ ] 全失敗時に `crowd_unavailable` エラーを返し（demo 出力なし）、health が degraded を反映
- [x] `G0` の SHA 実ファイル照合が通る（base 342,059,424 bytes / LoRA 8 件、
  HF 実ダウンロードで検証済み。その他の C/T/G ゲートは未計測）
- [ ] C1–C7 / T1–T6 / G1–G6 が実モデルで通る（定義だけでない）
- [ ] 学習データの opt-in / 保持期間が文書化

**conditional**: コード・单体・モック E2E は通るが実 pin / 実ノード検証が未
**no-go**: 空の成功、固定 canvas、未 pin expert が「動いている」と見える状態

## 現状判定（2026-11-28 時点）

**conditional**:
- Theia 206 tests pass（本レビュー時に実測）。flaxia-crowd はリリース準備を進行中。
- コード上の配線は完備（denoise fan-out / reduce / withLora / capability / WS）
- RQ3 解決: Rust Writer + `make_lora` CLI で実 `qwen3-dllm-lora` GGUF を生成し、
  `model-dev/adapters.json` に実 pin を記録。`validate:adapters -- --verify-download`
  で HF 実ファイルの SHA-256 / サイズ照合（G0 相当）が通る。
- T1 解決: vendored `@flaxia/node` 0.11.7 が Theia delta に 32 個の
  `tokenProbs` を付与し、Theia 側の SPEC T1 テストで検証済み。
- 未解決: **学習済み** adapter 重み（公開 pin はゼロ重みの no-op で base 出力を
  保持するため品質主張不可）、実ノード E2E、中央バイパス。よって go ではない。

## 次の意思決定

1. 実 adapter 成果物を誰がいつ作るか（ユーザー側のモデル作業に依存）
2. RQ3（LoRA→GGUF）を FriedFlaxia 側で実装するか Theia 側に置くか
3. RQ6（中央バイパス）の案 A/B/C/D をいつ決定するか
4. 継続学習 P0（信号の永続化）を Phase A と並行で進めるか
