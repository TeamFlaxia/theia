# Delta Canvas — Theia の分散アンサンブル中核

> 状態: T1–T4 と R1 実装済み。Crowd の `theia-inference` executor、FriedFlaxia の
> dLLM（pin 済み Q4_0）、SDK 0.8.0 が main に入っている。残りは T5（LoRA expert 配布）。
> 関連: `TeamFlaxia/flaxia-crowd#147`（契約）、`#149`（executor）、`#150`（swarm 削除）、
> `TeamFlaxia/friedflaxia#3`（denoise_step/LoRA）、`#4`（モデル pin）。

## 1. 位置づけ

Theia は **star 型**の分散推論にする。

```
                 ┌─ expert A (LoRA: code)  ─┐
Theia host ──────┼─ expert B (LoRA: math)  ─┼──► host reducer (canvas)
 (canvas v)      └─ expert C (LoRA: chat)  ─┘        │
        ▲                                            │
        └────────── next block round ◄───────────────┘
```

- `swarm-inference` の chain / layer split / WebRTC / hop HMAC は使わない。
- 各 expert は **普通の Crowd タスク**。host が fan-out し、host が reduce する。
- したがって coordinator にセッション機構は不要。host が唯一の writer。
- 「調停なし」は「モデル間の lead を決めない」という意味で、host の決定的な merge 関数は残す。

## 2. 確定した設計判断

| #   | 判断                                             | 理由                                                               |
| --- | ------------------------------------------------ | ------------------------------------------------------------------ |
| D1  | **LoRA Experts から始める**                      | base と tokenizer を共有でき、delta と confidence が直接比較できる |
| D2  | **`phase: 'generate' \| 'denoise'` を追加**      | 1 workload のまま、ベースラインと block round を両立               |
| D3  | **Delta は v1 `replace` のみ**                   | masked diffusion の基本操作と一致。offset/長さ交渉が不要           |
| D4  | **v1 は commit-once**（`allowRevisions: false`） | 発散しないことを最優先。改訂は v1.5                                |
| D5  | **挿入・削除は v2**                              | 安定 span ID と Levenshtein アラインメントが必要                   |
| D6  | **異種トークナイザは byte-level で後続**         | まず同一 tokenizer で merge 力学を検証                             |

## 3. 状態モデル

```ts
CanvasState = { version, text, spans: SpanState[] }
SpanState   = {
  id, start, end, committed, open,
  evidence: Map<text, Candidate>,
  experts: Set<expert>,
  revisionCount, cooldownUntil,
}
Candidate   = { text, weight, experts, firstRound, lastRound }
SpanState  += { committedSupport }  # commit 時の support 数
```

- `replace` は **span スロット**に対して行う。commit 時に span の長さが変わっても、
  同じパスで後続 span を rebase するので span ID は安定。
- evidence は重みの和。ラウンド内では **expert×span ごとに最強候補のみ**を採用し、
  同点は text の code-unit 順で決めるので到着順に依存しない。
- `seenDeltaIds` により再送は冪等。
- commit 後の evidence は勝者 1 件に畳む。改訂時に古い候補が残らない。

### 射影（projection）

```
top = argmax(weight, support, firstRound, text)
margin = top.weight - second.weight
```

決定的なタイブレーク（weight → support → firstRound → UTF-16 code-unit 順）なので、
同じ delta 集合からは常に同じ canvas になる。`localeCompare` はロケール依存で
同値になる文字列もあるため使わない。

## 4. Confidence の校正

生の自己申告 confidence は過信・相関誤差を持つ。ホストは判定者なしで次を掛ける。

```
weight = p(token) × reliability(expert) × freshness(round) × stability
```

- `p(token)`: `tokenProbs` があれば自己申告との小さい方（幾何平均）。
- `reliability`: Beta 事後分布。commit で勝った expert は α+1、負けた expert は β+1。
  上限 64 observation でスケールし、初期の勝率が永久に固定されないようにする。
  `__proto__` などのプロトタイプ名は own-property 判定で既定値 0.5 に落とす。
- `allowedExperts` / `expectedRound` / `expectedBaseVersion`: ホストがタスク発行時に
  スタンプし、ノードの自己申告 expert・round・baseVersion と照合する。
- `freshness`: `decay^max(0, round - delta.round, ageRounds)`。
- `stability`: 将来の trajectory 安定性用（既定 1）。

`reliability` は **生存時間による自己教師**で、「調停なし」でも
「どの expert の confidence を信じるか」を学習できる。

## 5. Commit gate

`decideSpan` は次をすべて満たすときだけ commit する。
1. 候補が現在の committed と異なる（同じなら `unchanged`）
2. commit 済みなら revisions 有効・`revisionCount < revisionBudget`・cooldown 経過
3. `support >= config.minSupport`（distinct experts）
4. `round - firstRound + 1 >= config.minRounds`（持続）
5. `margin >= config.margin`

v1 は `allowRevisions: false` なので、commit 済み span への別候補は parse 時に
`rejectedLocked` として落ち、**振動しない**（同一候補は `unchanged`）。v1.5 では
同じ gate で改訂を許可する。`allowRevisions` のときは coverage 1 でも `complete`
にせず、patience / maxRounds で停止する。commit 後の supported 数は
`committedSupport` に保存し、evidence が decay しても agreement は保つ。
（v1.5 では incumbent の evidence が decay しきると、低 confidence の挑戦者でも
改訂できる。改訂を止めたいホストは dispatch 時に headroom と cooldown を調整する。）

停止条件:
- 全 span committed → `complete`
- `patience` ラウンド連続で commit なし → `stalled`
- `maxRounds` → `max-rounds`

## 6. 実装

| ファイル                      | 役割                                                                  |
| ----------------------------- | --------------------------------------------------------------------- |
| `src/lib/core/types.ts`       | `TheiaCanvas` / `TheiaDelta` / `TheiaEditOp`                          |
| `src/lib/core/delta.ts`       | 非信頼入力の検証・正規化・token 確率                                  |
| `src/lib/core/canvas.ts`      | evidence、射影、commit、rebase、agreement                             |
| `src/lib/core/confidence.ts`  | Beta reliability、freshness、校正                                     |
| `src/lib/core/convergence.ts` | commit gate、停止条件                                                 |
| `src/lib/core/ensemble.ts`    | 1 ラウンドの reducer、統計                                            |
| `tests/ensemble.test.ts`      | 収束・振動防止・冪等性・順序非依存・改訂・expert 偽装・prototype 安全 |

`reduceRound` は入力 state を変更しない（reliability も clone する）ので、
同じ state と delta 列から同じ結果を再生できる。

## 7. 次のステップ

1. ~~**T1**: Crowd SDK の `theia-inference` 契約~~（#147、済）。
2. ~~**T3**: FriedFlaxia の `denoise_step` / LoRA / モデル pin~~（#3, #4、済）。
3. ~~**T4**: Crowd の `theia-inference` executor と `ROUTABLE_WORKLOADS`~~（#149、済）。
4. ~~**R1**: `swarm-inference` 削除と SDK 0.8.0~~（#150、済）。
5. **T5**: LoRA expert の配布・capability routing・warm cache（次）。

## 8. テスト

```bash
cd theia
npm test          # 全テスト（core / server / adapters / runtime / model-dev）
npm run typecheck
npx biome check src/lib/core tests/ensemble.test.ts
```
