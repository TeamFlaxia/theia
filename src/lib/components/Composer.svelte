<script lang="ts">
import Icon from './Icon.svelte';

let {
  streaming = false,
  onsend,
  onstop,
}: {
  streaming?: boolean;
  onsend: (text: string) => void;
  onstop: () => void;
} = $props();

let value = $state('');
let textarea: HTMLTextAreaElement | undefined = $state();

function resize(): void {
  if (!textarea) return;
  textarea.style.height = 'auto';
  textarea.style.height = `${Math.min(textarea.scrollHeight, 200)}px`;
}

function submit(): void {
  const text = value.trim();
  if (!text || streaming) return;
  value = '';
  queueMicrotask(resize);
  onsend(text);
}

function keydown(event: KeyboardEvent): void {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submit();
  }
}
</script>

<div class="mx-auto w-full max-w-3xl px-4 pb-4 md:px-6 md:pb-5">
  <div class="composer-shell px-3 pt-2.5 pb-2 md:px-4">
    <textarea
      bind:this={textarea}
      bind:value
      oninput={resize}
      onkeydown={keydown}
      rows="1"
      placeholder="Theia にメッセージを送る"
      class="max-h-[200px] w-full resize-none bg-transparent px-1 py-1.5 text-[0.9375rem] leading-relaxed text-ink outline-none placeholder:text-ink-faint"
    ></textarea>

    <div class="mt-1 flex items-center justify-between gap-2 px-0.5">
      <div class="flex items-center gap-1">
        <button
          type="button"
          class="btn-ghost h-8 w-8 opacity-60"
          title="添付は近日対応"
          aria-label="Attach"
          disabled
        >
          <Icon name="paperclip" size={16} />
        </button>
        <span class="hidden text-[0.6875rem] text-ink-faint sm:inline">
          Enter で送信 · Shift+Enter で改行
        </span>
      </div>

      {#if streaming}
        <button type="button" class="send-btn" onclick={onstop} aria-label="Stop generating">
          <Icon name="stop" size={15} />
        </button>
      {:else}
        <button
          type="button"
          class="send-btn"
          onclick={submit}
          disabled={value.trim().length === 0}
          aria-label="Send message"
        >
          <Icon name="send" size={16} />
        </button>
      {/if}
    </div>
  </div>

  <p class="mt-2 text-center text-[0.6875rem] leading-relaxed text-ink-faint">
    Theia は Flaxia Crowd の分散推論デモです。応答はモデルの品質を保証しません。
  </p>
</div>
