<script lang="ts">
import type { Conversation } from '../chat/store.svelte.ts';
import Icon from './Icon.svelte';
import TheiaMark from './TheiaMark.svelte';

interface Health {
  mode: string;
  inference: string;
  model: string;
  version: string;
  degraded?: boolean;
  reason?: string;
}

let {
  conversations,
  activeId,
  health = null,
  onselect,
  onnew,
  onremove,
  onclear,
  onclose,
}: {
  conversations: Conversation[];
  activeId: string | null;
  health?: Health | null;
  onselect: (id: string) => void;
  onnew: () => void;
  onremove: (id: string) => void;
  onclear: () => void;
  onclose: () => void;
} = $props();

function when(timestamp: number): string {
  const diff = Math.max(0, Date.now() - timestamp);
  const minutes = Math.floor(diff / 60_000);
  if (minutes < 1) return '今';
  if (minutes < 60) return `${minutes}分`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}時間`;
  const days = Math.floor(hours / 24);
  if (days < 7) return `${days}日`;
  return new Date(timestamp).toLocaleDateString('ja-JP', { month: 'numeric', day: 'numeric' });
}
</script>

<aside class="sidebar-surface flex h-full flex-col">
  <div class="flex items-center gap-2.5 px-3.5 py-3.5">
    <TheiaMark size={30} />
    <div class="min-w-0">
      <div class="text-[0.9375rem] font-semibold tracking-tight text-ink">Theia</div>
      <div class="text-[0.625rem] font-medium tracking-[0.14em] text-ink-faint uppercase">
        Flaxia Crowd
      </div>
    </div>
    <button type="button" class="btn-ghost ml-auto h-8 w-8 md:hidden" onclick={onclose} aria-label="Close navigation">
      <Icon name="close" size={16} />
    </button>
  </div>

  <div class="px-2.5">
    <button type="button" class="btn-primary h-10 w-full text-[0.875rem]" onclick={onnew}>
      <Icon name="plus" size={16} />
      New chat
    </button>
  </div>

  <div class="mt-3 min-h-0 flex-1 overflow-y-auto px-2.5 pb-2">
    <div class="px-1.5 pb-1 text-[0.625rem] font-semibold tracking-[0.14em] text-ink-faint uppercase">
      最近のチャット
    </div>

    {#if conversations.length === 0}
      <p class="px-1.5 py-2 text-[0.75rem] text-ink-faint">まだ会話がありません</p>
    {:else}
      {#each conversations as conversation (conversation.id)}
        <div class="group relative">
          <button
            type="button"
            class="nav-item pr-8"
            data-active={conversation.id === activeId}
            onclick={() => onselect(conversation.id)}
          >
            <Icon name="message" size={14} />
            <span class="truncate">{conversation.title}</span>
            <span class="ml-auto text-[0.625rem] text-ink-faint group-hover:hidden">
              {when(conversation.updatedAt)}
            </span>
          </button>
          <button
            type="button"
            class="absolute top-1/2 right-1 hidden -translate-y-1/2 rounded-md p-1 text-ink-faint hover:bg-ink/5 hover:text-red-600 group-hover:block"
            onclick={(event) => {
              event.stopPropagation();
              onremove(conversation.id);
            }}
            aria-label="Delete conversation"
          >
            <Icon name="trash" size={13} />
          </button>
        </div>
      {/each}
    {/if}
  </div>

  <div class="border-t border-line px-3 py-2.5">
    <div class="flex items-center justify-between gap-2">
      <div class="flex min-w-0 items-center gap-2">
        <span
          class="h-1.5 w-1.5 shrink-0 rounded-full {health?.inference === 'crowd'
            ? 'bg-emerald-500'
            : 'bg-brand'}"
        ></span>
        <div class="min-w-0">
          <div class="truncate text-[0.75rem] font-medium text-ink">
            {health?.model ?? 'theia-demo-2b'}
          </div>
          <div class="text-[0.625rem] text-ink-faint">
            {health?.degraded
              ? `Degraded${health.reason ? `: ${health.reason}` : ''}`
              : health?.inference === 'crowd'
                ? 'Crowd nodes'
                : 'Demo engine'}
          </div>
        </div>
      </div>
      <button
        type="button"
        class="btn-ghost h-7 w-7"
        onclick={onclear}
        title="Clear all conversations"
        aria-label="Clear all conversations"
      >
        <Icon name="trash" size={13} />
      </button>
    </div>
  </div>
</aside>
