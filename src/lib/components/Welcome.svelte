<script lang="ts">
import Icon from './Icon.svelte';
import TheiaMark from './TheiaMark.svelte';

let { onpick }: { onpick: (text: string) => void } = $props();

const suggestions = [
  { label: 'Theia の仕組みを教えて', icon: 'sparkles' as const },
  { label: 'Flaxia Crowd で何ができる？', icon: 'activity' as const },
  { label: '拡散言語モデルのマージとは', icon: 'cpu' as const },
  { label: 'デモの応答を見せて', icon: 'message' as const },
];
</script>

<div class="mx-auto flex w-full max-w-3xl flex-col items-center px-4 pt-10 pb-6 text-center md:pt-16">
  <div class="mb-5">
    <TheiaMark size={56} />
  </div>

  <h1 class="text-[1.75rem] font-semibold tracking-tight text-ink md:text-[2rem]">
    今日は何をお手伝いしましょう？
  </h1>
  <p class="mt-2 max-w-xl text-[0.9375rem] leading-relaxed text-ink-soft">
    Theia は、Flaxia Crowd の分散ノードで小さな拡散言語モデルを走らせ、そのトークン分布を
    非同期に重ね合わせるチャットサービスです。
  </p>

  <div class="mt-7 grid w-full max-w-2xl gap-2.5 sm:grid-cols-2">
    {#each suggestions as suggestion}
      <button
        type="button"
        class="paper-panel group flex items-center gap-3 rounded-2xl px-4 py-3 text-left transition hover:border-brand/40 hover:bg-brand-mist"
        onclick={() => onpick(suggestion.label)}
      >
        <span
          class="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-brand-soft text-brand-strong"
        >
          <Icon name={suggestion.icon} size={16} />
        </span>
        <span class="text-[0.875rem] font-medium text-ink group-hover:text-brand-deep">
          {suggestion.label}
        </span>
      </button>
    {/each}
  </div>

  <p class="mt-8 text-[0.75rem] text-ink-faint">
    いまはデモエンジンです。Crowd の dLLM ノードに接続すると同じ UI で実推論になります。
  </p>
</div>
