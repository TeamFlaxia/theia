<script lang="ts">
import '../app.css';
import { onMount } from 'svelte';
import { initCrowdNode } from '#lib/crowd-node.ts';

let { children } = $props();

onMount(() => {
  // ブラウザのみ。アイドル時に読み込み、同意バナー表示まではチャット UI を
  // 妨げない。ノード自体は SDK のバナーで同意された後に起動する。
  const defer =
    typeof requestIdleCallback === 'function'
      ? (run: () => void) => requestIdleCallback(run, { timeout: 2000 })
      : (run: () => void) => setTimeout(run, 500);
  defer(() => {
    void initCrowdNode().catch(() => {
      // オフライン等でバンドルが取れない場合は通常のチャットだけを続ける。
    });
  });
});
</script>

{@render children()}
