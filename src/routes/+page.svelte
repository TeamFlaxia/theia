<script lang="ts">
import { onMount } from 'svelte';
import { fetchHealth } from '#lib/chat/client.ts';
import { chat } from '#lib/chat/store.svelte.ts';
import ChatMessage from '#lib/components/ChatMessage.svelte';
import Composer from '#lib/components/Composer.svelte';
import Sidebar from '#lib/components/Sidebar.svelte';
import TheiaMark from '#lib/components/TheiaMark.svelte';
import Welcome from '#lib/components/Welcome.svelte';

type Health = Awaited<ReturnType<typeof fetchHealth>>;

let mobileNav = $state(false);
let health = $state<Health>(null);
let scrollArea: HTMLDivElement | undefined = $state();
let pinned = $state(true);

const messages = $derived(chat.messages);
const streaming = $derived(chat.streaming);
const lastContent = $derived(messages.at(-1)?.content ?? '');
const activeTitle = $derived(chat.active?.title ?? 'Theia');

onMount(() => {
  void fetchHealth().then((value) => {
    health = value;
  });

  const onKey = (event: KeyboardEvent) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      chat.newChat();
      mobileNav = false;
    }
  };
  window.addEventListener('keydown', onKey);
  return () => window.removeEventListener('keydown', onKey);
});

$effect(() => {
  // Reading the streaming content keeps the view pinned to the newest token.
  void lastContent;
  if (pinned && scrollArea) {
    scrollArea.scrollTop = scrollArea.scrollHeight;
  }
});

$effect(() => {
  document.title = activeTitle === 'New chat' ? 'Theia' : `${activeTitle} · Theia`;
});

function onScroll(): void {
  if (!scrollArea) return;
  pinned = scrollArea.scrollHeight - scrollArea.scrollTop - scrollArea.clientHeight < 96;
}

function send(text: string): void {
  void chat.send(text);
}

function newChat(): void {
  chat.newChat();
  mobileNav = false;
}
</script>

<div class="app-shell flex h-dvh overflow-hidden">
  <div class="hidden w-[268px] shrink-0 md:block">
    <Sidebar
      conversations={chat.conversations}
      activeId={chat.activeId}
      {health}
      onselect={(id) => chat.select(id)}
      onnew={newChat}
      onremove={(id) => chat.remove(id)}
      onclear={() => chat.clearAll()}
      onclose={() => {
        mobileNav = false;
      }}
    />
  </div>

  {#if mobileNav}
    <div class="fixed inset-0 z-40 md:hidden">
      <button
        type="button"
        class="absolute inset-0 bg-ink/30"
        onclick={() => {
          mobileNav = false;
        }}
        aria-label="Close navigation"
      ></button>
      <div class="absolute inset-y-0 left-0 w-[284px] max-w-[86vw] shadow-2xl">
        <Sidebar
          conversations={chat.conversations}
          activeId={chat.activeId}
          {health}
          onselect={(id) => {
            chat.select(id);
            mobileNav = false;
          }}
          onnew={newChat}
          onremove={(id) => chat.remove(id)}
          onclear={() => chat.clearAll()}
          onclose={() => {
            mobileNav = false;
          }}
        />
      </div>
    </div>
  {/if}

  <main class="flex min-w-0 flex-1 flex-col">
    <header
      class="flex h-14 shrink-0 items-center justify-between gap-2 border-b border-line/70 px-3 md:px-6"
    >
      <div class="flex min-w-0 items-center gap-2">
        <div class="flex items-center gap-2 md:hidden">
          <TheiaMark size={24} />
          <span class="text-[0.9375rem] font-semibold tracking-tight">Theia</span>
        </div>

        <div class="hidden min-w-0 items-center gap-2 md:flex">
          <span class="truncate text-[0.8125rem] font-medium text-ink">{activeTitle}</span>
          <span
            class="shrink-0 rounded-full border border-line bg-paper-card px-2 py-0.5 text-[0.6875rem] text-ink-soft"
          >
            {health?.model ?? 'theia-demo-2b'}
          </span>
        </div>
      </div>

      <div class="flex items-center gap-1.5">
        <span
          class="hidden items-center gap-1.5 rounded-full border border-line bg-paper-card px-2.5 py-1 text-[0.6875rem] text-ink-soft sm:inline-flex"
        >
          <span
            class="h-1.5 w-1.5 rounded-full {health?.inference === 'crowd'
              ? 'bg-emerald-500'
              : 'bg-brand'}"
          ></span>
          {health?.inference === 'crowd' ? 'Crowd' : 'Demo'}
        </span>
      </div>
    </header>

    <div
      bind:this={scrollArea}
      onscroll={onScroll}
      class="chat-scroll relative flex-1 overflow-y-auto"
    >
      {#if messages.length === 0}
        <Welcome onpick={send} />
      {:else}
        <div class="mx-auto w-full max-w-3xl space-y-5 px-4 py-6 md:px-6">
          {#each messages as message, index (message.id ?? index)}
            <ChatMessage
              {message}
              streaming={streaming && index === messages.length - 1 && message.role === 'assistant'}
            />
          {/each}

          {#if chat.error}
            <div class="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-[0.8125rem] text-red-700">
              {chat.error}
            </div>
          {/if}
        </div>
      {/if}
    </div>

    <Composer {streaming} onsend={send} onstop={() => chat.abort()} />
  </main>
</div>
