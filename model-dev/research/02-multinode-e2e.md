# RQ5 — 実ノード cross-repo E2E 計画

## 目的

「複数 expert が同じ canvas version に提案し、host が reduce して commit する」ことを
**実 Crowd orchestrator + 実ノード + 実 LoRA adapter** で証明する。

## 環境

| 役割           | 設定                                                                                                        |
| -------------- | ----------------------------------------------------------------------------------------------------------- |
| Orchestrator   | flaxia-crowd worker（既存 deploy を使用）                                                                   |
| Node A         | `capabilities:['theia-inference']`, `THEIA_LORA_ADAPTERS` に `code` pin                                     |
| Node B         | 同じく `math` pin                                                                                           |
| Node C（任意） | `chat` pin                                                                                                  |
| Host           | `THEIA_INFERENCE_MODE=crowd THEIA_ENSEMBLE=1 THEIA_ENSEMBLE_EXPERTS=code,math THEIA_ENSEMBLE_SEND_EXPERT=1` |

## 手順

1. **登録確認**: `/crowd/nodes/register` で `expertCapabilities` が `theia-expert-code`, `theia-expert-math` になっているか。
2. **配置確認**: theia が `expert:'code'` タスクを送り、Node A に配置されるか（`placementReason` を記録）。
3. **heartbeat 確認**: `modelCache` に `adapterId:'code'` / `'math'` が残っているか（dedupe キーに adapterId が入っているか）。
4. **fan-out**: 同じ `canvas.version` を 2 expert が受け取ることを、タスク payload のログで確認。
5. **reduce**: `result.deltas` に 2 expert 分があり、`stats.received >= 2` を確認。
6. **commit**: SSE token が span 順に流れ、最終テキストが期待どおりか。
7. **決定性**: 同一 prompt を 2 回送り、canvas / commit 系列が一致するか。
8. **可用性**: Node B を停止して `allSettled` で継続するか（空成功にならないか）。
9. **失敗時**: `THEIA_LORA_ADAPTERS` を外したノードだけにした場合に
   `crowd_unavailable` エラーイベントになるか（demo には落ちない）。

## 記録する指标

| 指标                  | 期待                                     |
| --------------------- | ---------------------------------------- |
| TTFT                  | WS subscribe 有効なら生成完了を待たない  |
| ラウンド数            | `minSupport` と `minRounds` の設定どおり |
| `stats.received`      | ≥2（2 expert）                           |
| 重複 commit           | 0                                        |
| `meta.nodes[].status` | 実 dispatched と一致                     |
| `degraded`            | 成功時 false / 全失敗時 true             |

## 自動化

- CI に実ノード job を追加するのは重いので、まずは手動 runbook として本ファイルを使う。
- 安定したら `scripts/e2e-multinode.mjs` に昇格させ、CI で nightly 実行する。

## 完了条件

- [ ] 2 expert の commit が 1 ラウンドで観測されたログ
- [ ] 同一入力の 2 回再生が一致
- [ ] 片 expert 停止でも他 expert で継続
- [ ] 実 pin が無い構成で `crowd_unavailable` エラー（demo 出力なし）
