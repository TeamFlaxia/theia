# Theia Alpha のリリース手順（内部テスト限定）

> **この alpha は本番リリースではありません。** 内部テストとアルゴリズム検証
> のためだけに配布します。学習済みの high-quality expert 重みはなく、
> LoRA adapter は内部テスト用の成果物です。認証 / レート制限 / 本番向け
> observability / block・KV cache はありません。複数ノードをまたぐ E2E の
> 動作証拠もまだありません。公開環境に晒さないでください。

## バージョンとタグ

- バージョン: `0.1.0-alpha.2`
- タグ形式: `theia-v<version>`（例: `theia-v0.1.0-alpha.2`）
- GitHub Release: **prerelease**（`--prerelease`）

タグは main の CI（cross-repo Rust CLI E2E を含む）が通ったコミットに付けます。
リリース workflow も CI と同じく `TeamFlaxia/friedflaxia` を checkout し、
`npm test` のログに `es-lora: toEsRound` の実行証跡がない場合は失敗します
（E2E のサイレント skip を許しません）。Theia repo には vendored な
FriedFlaxia の commit pin がないため、CI と同じ `main` ref を使います。

タグトリガーの CD / Release は、`theia-v<version>` というタグが `package.json`
の `version` と完全一致することを前提にしています（不一致なら workflow は
失敗します）。**現時点で存在するタグは `theia-v0.1.0-alpha.1` だけで、コード側は
`0.1.0-alpha.2` です。** タグトリガーのリリース / CD を動かすには
`theia-v0.1.0-alpha.2` のタグを別途作成して push する必要があります。

バージョンを上げるときは、以下をすべて同じ値に揃えます。
- `package.json` の `version`
- `package-lock.json` のルート `version`（2 箇所。`npm ci` の整合性のため）
- `src/lib/server/compose.ts` の `THEIA_VERSION`（`/api/health` が返す値）

```bash
# 例（git 操作はリリース担当者が実行）
git tag -a theia-v0.1.0-alpha.2 -m "Theia alpha 0.1.0-alpha.2 (internal test)"
git push origin theia-v0.1.0-alpha.2
```

## 自動リリース（GitHub Actions）

`.github/workflows/release.yml` は `theia-v*` のタグ push と
`workflow_dispatch` のみで動きます。
1. タグ名が `package.json` の version と完全一致することを検証
   （不一致ならジョブ失敗）。
2. `npm ci` → `npm run lint` → `npm run typecheck` → `npm test` →
   `npm run build`。
3. `dist/` を `theia-alpha-<version>.tgz` に固め、GitHub Release に添付。
   既存 Release がある場合は `gh release upload --clobber` で上書き。
4. Release は `prerelease: true`。成果物は tarball のみで、npm registry へ
   publish しません。

## 継続デプロイ（Cloudflare Pages / alpha プレビュー）

`.github/workflows/deploy-pages.yml` は `theia-v*` のタグ push と
`workflow_dispatch` で動きます。lint / typecheck / cross-repo Rust CLI E2E /
`npm run validate:base` / `npm run validate:adapters -- --verify-download` /
`npm run build` をすべて通したあと、既定では `--branch=alpha` で Pages に
配置します。alpha ブランチの配置先は `https://alpha.<project>.pages.dev` の
プレビュー URL です。

ただし **Pages の Secret / 環境変数はプロジェクト単位** です。ブランチごとに
変わるのはデプロイ先の URL とエイリアスだけで、`CROWD_API_KEY` や
`THEIA_ALLOWED_ORIGIN` などの Secret は alpha 配置でも main 配置でも同じ
プロジェクト全体に適用されます。つまり「alpha だけ別の認証情報を持つ」ような
完全なブランチ分離はできません。CD の Secret 設定ステップもプロジェクトに
対して実行されるため、alpha を配置するジョブでも値は共有されます。

実際の Crowd 認証情報（`CROWD_API_KEY`）を有効にした状態で確認したい場合は、
production branch（main）に配置して `https://theia-38k.pages.dev` で動作確認
します。`workflow_dispatch` の `branch` 入力に `main` を指定すると main へ
配置できます（タグ push の既定は `alpha` のままです）。

事前準備（1 回だけ）:

```bash
# Pages プロジェクトが無い場合のみ
npx wrangler pages project create theia --production-branch main
```

GitHub Repository secrets に以下を設定してください（値はリポジトリに書きません）。
- `CLOUDFLARE_ACCOUNT_ID` — Cloudflare アカウント ID
- `CLOUDFLARE_API_TOKEN` — _Account > Cloudflare Pages > Edit_ 権限の専用トークン

`GITHUB_TOKEN` は workflow の `permissions: deployments: write` により自動で
提供されます。手動で配置したい場合は Actions タブの `Deploy Theia Alpha to
Cloudflare Pages` を `workflow_dispatch` で起動し、`branch` を指定します。

## 手動デプロイ（CD を使わない場合）

```bash
git checkout theia-v0.1.0-alpha.2
npm ci
npm run build

# 非ローカル環境では THEIA_ALLOWED_ORIGIN を必ず設定する（未設定は origin チェック無し）
printf '%s' 'https://theia-38k.pages.dev' | npx wrangler pages secret put THEIA_ALLOWED_ORIGIN --project-name theia

npx wrangler pages deploy dist --project-name theia --branch alpha
```

`THEIA_ALLOWED_ORIGIN` には実際の UI origin（本番 Pages の
`https://theia-38k.pages.dev`）を入れ、リポジトリや `wrangler.toml` に
real な origin / secret を書かないでください。CD でも同じ値が
プロジェクトの Secret として設定されます。

シークレットは Pages project 側に設定します（リポジトリには置きません）。

```bash
npx wrangler pages secret put CROWD_API_KEY --project-name theia
npx wrangler pages secret put CROWD_ORCHESTRATOR_URL --project-name theia
```

Crowd を使う場合は `THEIA_INFERENCE_MODE=crowd` と上記 2 つを設定します。
Delta Canvas / LoRA expert はそれぞれ `THEIA_ENSEMBLE=1` /
`THEIA_ENSEMBLE_SEND_EXPERT=1` の opt-in で、Crowd 側 T5 の adapter pin と
`theia-expert-*` capability が前提です。

デプロイ後は `GET /api/health` で `version` と `degraded` / `reason` を確認
してください（レスポンス例は [api.md](api.md)）。

## ロールバック

alpha で問題が見つかった場合は、前のタグのビルドを再デプロイします。

```bash
git checkout <前の theia-v* タグ>
npm ci
npm run build
# 通常は alpha プレビューを戻すので --branch alpha を明示する
npx wrangler pages deploy dist --project-name theia --branch alpha
```

本番（`https://theia-38k.pages.dev`）を戻す場合は `--branch main` を指定します
（`wrangler pages deploy` の既定は production branch なので、`--branch` を
省略すると main 向けになります）。ブランチに関係なく Secret はプロジェクト
全体に適用されるため、ロールバック時に個別の認証情報を切り替えることは
できません。

必要なら Cloudflare Pages のダッシュボードから過去の deployment を選択して
ロールバックしても構いません。ロールバック後も
`GET /api/health` で version / inference / degraded を確認し、
影響範囲（会話は `localStorage` にありサーバー側に残らないこと）を伝えて
ください。壊れた alpha の GitHub Release は削除せず、prerelease のまま
既知の問題として残すか、再リリース时用のタグを別途切ります。
