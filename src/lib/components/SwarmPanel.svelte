<script lang="ts">
import type { SwarmMeta, SwarmNode } from '../core/types.ts';
import Icon from './Icon.svelte';

let { meta, onclose }: { meta: SwarmMeta | null; onclose: () => void } = $props();

const latest = $derived(meta?.merge.steps.at(-1) ?? null);
const ratio = $derived(
  latest && latest.totalSteps > 0 ? Math.min(latest.step / latest.totalSteps, 1) : 0,
);

const RULE_LABEL: Record<string, string> = {
  'confidence-count': 'Self-Repulsion',
  'logit-mean': 'Logit mean',
  'probability-mean': 'Probability mean',
  poe: 'Product of Experts',
};

function statusClass(status: SwarmNode['status']): string {
  switch (status) {
    case 'committed':
      return 'bg-emerald-500';
    case 'denoising':
      return 'bg-brand animate-pulse';
    case 'dropped':
      return 'bg-red-400';
    default:
      return 'bg-ink-faint/50';
  }
}
</script>

<aside
  class="sidebar-surface flex h-full flex-col [border-right:0] [border-left:1px_solid_var(--color-line)]"
>
  <div class="flex items-center justify-between gap-2 border-b border-line px-3.5 py-3">
    <div class="flex items-center gap-2">
      <Icon name="activity" size={15} />
      <span class="text-[0.8125rem] font-semibold tracking-tight text-ink">Swarm</span>
    </div>
    <button type="button" class="btn-ghost h-7 w-7 xl:hidden" onclick={onclose} aria-label="Close swarm panel">
      <Icon name="close" size={14} />
    </button>
  </div>

  {#if !meta}
    <div class="flex flex-1 flex-col items-center justify-center px-5 text-center">
      <div class="grid h-10 w-10 place-items-center rounded-xl bg-brand-soft text-brand-strong">
        <Icon name="cpu" size={19} />
      </div>
      <p class="mt-3 text-[0.8125rem] font-medium text-ink">No denoise session yet</p>
      <p class="mt-1 text-[0.75rem] leading-relaxed text-ink-faint">
        メッセージを送ると、参加ノードとマージの進捗がここに表示されます。
      </p>
    </div>
  {:else}
    <div class="min-h-0 flex-1 overflow-y-auto px-3.5 py-3">
      <div class="flex items-center justify-between gap-2">
        <span
          class="rounded-full px-2 py-0.5 text-[0.625rem] font-semibold tracking-wide uppercase {meta.engine ===
          'crowd'
            ? 'bg-emerald-100 text-emerald-700'
            : 'bg-brand-soft text-brand-deep'}"
        >
          {meta.engine}
        </span>
        <span class="truncate font-mono text-[0.6875rem] text-ink-faint">{meta.model}</span>
      </div>

      <div class="mt-3 grid grid-cols-2 gap-2">
        <div class="rounded-xl border border-line bg-paper-card px-2.5 py-2">
          <div class="text-[0.625rem] tracking-wide text-ink-faint uppercase">Paths</div>
          <div class="text-[0.9375rem] font-semibold text-ink">{meta.paths}</div>
        </div>
        <div class="rounded-xl border border-line bg-paper-card px-2.5 py-2">
          <div class="text-[0.625rem] tracking-wide text-ink-faint uppercase">Rule</div>
          <div class="truncate text-[0.8125rem] font-semibold text-ink">
            {RULE_LABEL[meta.merge.rule] ?? meta.merge.rule}
          </div>
        </div>
        <div class="rounded-xl border border-line bg-paper-card px-2.5 py-2">
          <div class="text-[0.625rem] tracking-wide text-ink-faint uppercase">Temp</div>
          <div class="text-[0.9375rem] font-semibold text-ink">{meta.merge.temperature}</div>
        </div>
        <div class="rounded-xl border border-line bg-paper-card px-2.5 py-2">
          <div class="text-[0.625rem] tracking-wide text-ink-faint uppercase">Strength</div>
          <div class="text-[0.9375rem] font-semibold text-ink">{meta.merge.strength}</div>
        </div>
      </div>

      {#if meta.notice}
        <div class="mt-3 rounded-xl border border-brand/20 bg-brand-mist px-3 py-2">
          <p class="text-[0.6875rem] leading-relaxed text-brand-deep">{meta.notice}</p>
        </div>
      {/if}

      <div class="mt-4">
        <div class="mb-1.5 flex items-center justify-between text-[0.6875rem]">
          <span class="font-medium text-ink">Denoise progress</span>
          <span class="font-mono text-ink-faint">
            {latest ? `${latest.step}/${latest.totalSteps}` : '—'}
          </span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style={`width: ${Math.round(ratio * 100)}%`}></div>
        </div>
        <div class="mt-2 flex items-center justify-between text-[0.6875rem] text-ink-faint">
          <span>committed {latest?.committed ?? 0}</span>
          <span>masked {latest?.masked ?? 0}</span>
          <span>conf {latest ? latest.confidence.toFixed(2) : '—'}</span>
        </div>
      </div>

      <div class="mt-4">
        <div class="mb-1.5 flex items-center justify-between text-[0.6875rem]">
          <span class="font-medium text-ink">Nodes</span>
          <span class="text-ink-faint">{latest?.activeNodes ?? 0} active</span>
        </div>
        <div class="space-y-1.5">
          {#each meta.nodes as node (node.id)}
            <div class="node-chip">
              <span class="flex min-w-0 items-center gap-1.5">
                <span class="h-1.5 w-1.5 shrink-0 rounded-full {statusClass(node.status)}"></span>
                <span class="truncate font-mono text-[0.6875rem] text-ink">{node.label}</span>
                {#if node.region}
                  <span class="rounded bg-ink/5 px-1 text-[0.5625rem] text-ink-faint">
                    {node.region}
                  </span>
                {/if}
              </span>
              <span class="flex items-center gap-1.5">
                <span class="h-1 w-10 overflow-hidden rounded-full bg-ink/10">
                  <span
                    class="block h-full rounded-full bg-brand"
                    style={`width: ${Math.round(node.confidence * 100)}%`}
                  ></span>
                </span>
                <span class="w-7 text-right font-mono text-[0.625rem] text-ink-faint">
                  {node.confidence.toFixed(2)}
                </span>
              </span>
            </div>
          {/each}
        </div>
      </div>

      <p class="mt-4 text-[0.625rem] leading-relaxed text-ink-faint">
        各ノードのトークン分布を confidence と鮮度で重み付けし、Self-Repulsion の count penalty
        で重複を抑えています。
      </p>
    </div>
  {/if}
</aside>
