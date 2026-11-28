# RQ6 — 中央オーケストレータ回避の設計調査

## 問題

現状は WS subscribe でポーリングを消したが、**submit と配置は依然として中央 orchestrator**。
「中央サーバーを減らす」を完成させるには、ホットパス（token 配信）をノード→クライアント直接にする必要がある。

## 候補比較

| 案                             | 概要                                                                                   | 利点                               | リスク                                  |
| ------------------------------ | -------------------------------------------------------------------------------------- | ---------------------------------- | --------------------------------------- |
| A. 短期 token をブラウザへ渡す | host が `subscribeToken` をクライアントへ返し、ブラウザが直接 `/crowd/subscribe` に WS | 中央中継なし、既存 WS 契約を再利用 | token 露出、Origin 制約、tenant 境界    |
| B. Durable Object pub/sub      | Worker がチャンネルを中継するが、HTTP ポーリングは消える                               | 既存認証を再利用                   | 依然として中央、コスト                  |
| C. WebRTC data channel         | ノードとブラウザを P2P 接続                                                            | 完全なバイパス                     | NAT / シグナリング / ブラウザ-node 権限 |
| D. callbackUrl webhook         | host が callback を受け取り SSE へ中継                                                 | 実装が軽い                         | host が依然ホットパス                   |

## 調査項目

1. `subscribeToken` の寿命とスコープ（`flaxia-crowd/packages/worker/src/security.ts` の署名トークン）
2. `/crowd/subscribe` の Origin / tenant 検証（ブラウザ直接接続が可能か）
3. `flaxia-subscribe-v1` の flow-control ack をブラウザ側で扱えるか
4. トークンをクライアントへ渡すときの XSS / ログ / Referer リスク
5. Node 側が複数クライアントに同じ delta を配る場合の broadcast 契約

## 決定基準

- セキュリティ: 長期 API キーがブラウザに渡らないこと
- レイテンシ: 最初の token が生成完了を待たないこと
- 運用: 既存の署名・tenant・capability モデルを壊さないこと

## 成果物

- [ ] 比較表 with 決定（A/B/C/D）
- [ ] 選択案のシーケンス図
- [ ] 必要な API / スキーマ変更一覧
- [ ] セキュリティレビュー（盲目的に 3 エージェント）

## 現状の結論（未調査時点）

案 A が最も既存契約に近い。ただし **トークン露出のレビューが完了するまでは実装しない**。
