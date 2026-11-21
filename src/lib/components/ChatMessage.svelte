<script lang="ts">
import { parseMessage } from '../chat/markdown.ts';
import type { ChatMessage as Message } from '../core/types.ts';
import Icon from './Icon.svelte';
import TheiaMark from './TheiaMark.svelte';

let { message, streaming = false }: { message: Message; streaming?: boolean } = $props();

const isUser = $derived(message.role === 'user');
const blocks = $derived(parseMessage(message.content));
let copied = $state(false);

async function copy(): Promise<void> {
  try {
    await navigator.clipboard.writeText(message.content);
    copied = true;
    setTimeout(() => {
      copied = false;
    }, 1400);
  } catch {
    // Clipboard can be unavailable outside a secure context.
  }
}
</script>

{#if isUser}
  <div class="msg-enter flex justify-end">
    <div
      class="bubble-user max-w-[85%] px-4 py-2.5 text-[0.9375rem] leading-relaxed whitespace-pre-wrap break-words"
    >
      {message.content}
    </div>
  </div>
{:else}
  <div class="msg-enter flex gap-3">
    <div class="mt-0.5 shrink-0">
      <TheiaMark size={30} />
    </div>

    <div class="min-w-0 flex-1">
      <div class="mb-1 flex items-center gap-2">
        <span class="text-[0.8125rem] font-semibold tracking-tight text-ink">Theia</span>
        {#if streaming}
          <span class="text-[0.6875rem] font-medium tracking-wide text-brand">generating</span>
        {/if}
      </div>

      <div class="assistant-card px-4 py-3">
        {#if message.content.length === 0 && streaming}
          <div class="flex items-center gap-1.5 py-1">
            <span class="thinking-dot"></span>
            <span class="thinking-dot"></span>
            <span class="thinking-dot"></span>
          </div>
        {:else}
          <div class="text-[0.9375rem] leading-relaxed text-ink">
            {#each blocks as block}
              {#if block.type === 'space'}
                <div class="h-3"></div>
              {:else if block.type === 'heading'}
                {#if block.level <= 2}
                  <h3 class="mt-1 mb-1.5 text-[1.0625rem] font-semibold tracking-tight text-ink">
                    {block.text}
                  </h3>
                {:else}
                  <h4 class="mt-1 mb-1.5 text-[0.9375rem] font-semibold tracking-tight text-ink">
                    {block.text}
                  </h4>
                {/if}
              {:else if block.type === 'list'}
                {#if block.ordered}
                  <ol class="my-1.5 list-decimal space-y-1 pl-5">
                    {#each block.items as item}
                      <li>{item}</li>
                    {/each}
                  </ol>
                {:else}
                  <ul class="my-1.5 list-disc space-y-1 pl-5">
                    {#each block.items as item}
                      <li>{item}</li>
                    {/each}
                  </ul>
                {/if}
              {:else if block.type === 'code'}
                <div class="my-2 overflow-hidden rounded-xl border border-line bg-[#1b2330]">
                  <div class="flex items-center justify-between border-b border-white/10 px-3 py-1.5">
                    <span class="text-[0.6875rem] font-medium tracking-wide text-white/60">
                      {block.lang || 'code'}
                    </span>
                  </div>
                  <pre class="overflow-x-auto px-3 py-2.5"><code class="font-mono text-[0.8125rem] leading-relaxed text-[#e8eefc]">{block.content}</code></pre>
                </div>
              {:else}
                <p class="whitespace-pre-wrap break-words">{block.text}</p>
              {/if}
            {/each}
            {#if streaming}
              <span class="stream-caret"></span>
            {/if}
          </div>
        {/if}

        {#if !streaming && message.content}
          <div class="mt-2 flex items-center gap-1">
            <button
              type="button"
              class="btn-ghost h-7 px-2 text-[0.75rem]"
              onclick={copy}
              aria-label="Copy message"
            >
              <Icon name={copied ? 'check' : 'message'} size={13} />
              {copied ? 'Copied' : 'Copy'}
            </button>
          </div>
        {/if}
      </div>
    </div>
  </div>
{/if}
