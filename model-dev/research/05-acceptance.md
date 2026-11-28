# Phase E — 受入れ判定

## go / no-go の定義

**go（本格リリース）**: 以下すべてを満たす
- [ ] 実 base + 実 LoRA GGUF が存在し、`THEIA_LORA_ADAPTERS` に実 pin が設定されている
- [ ] 2 ノード以上で 2 expert の delta が同じ canvas version に集まり commit する（E2E ログ）
- [ ] 同一入力の 2 回再生が一致（T3）
- [ ] 片 expert 停止でも他 expert で継続（allSettled）
- [ ] 全失敗時に demo へフォールバックし、health が degraded を反映
- [ ] `G0` の SHA 実ファイル照合が通る
- [ ] C1–C7 / T1–T6 / G1–G6 が実モデルで通る（定義だけでない）
- [ ] 学習データの opt-in / 保持期間が文書化

**conditional**: コード・单体・モック E2E は通るが実 pin / 実ノード検証が未
**no-go**: 空の成功、固定 canvas、未 pin expert が「動いている」と見える状態

## 現状判定（2026-11-28 時点）

**conditional**:
- Theia 168 tests / flaxia-crowd SDK 101 / node 395 / worker 198 pass
- コード上の配線は完備（denoise fan-out / reduce / withLora / capability / WS）
- 未解決: 実 LoRA GGUF と pin、実ノード E2E、LoRA→GGUF コンバータ、中央バイパス

## 次の意思決定

1. 実 adapter 成果物を誰がいつ作るか（ユーザー側のモデル作業に依存）
2. RQ3（LoRA→GGUF）を FriedFlaxia 側で実装するか Theia 側に置くか
3. RQ6（中央バイパス）の案 A/B/C/D をいつ決定するか
4. 継続学習 P0（信号の永続化）を Phase A と並行で進めるか
