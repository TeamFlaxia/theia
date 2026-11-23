<script lang="ts">
import { ICON_PATHS, type IconName } from './icons.ts';

let {
  name,
  size = 18,
  strokeWidth = 1.8,
  class: className = '',
}: { name: IconName; size?: number; strokeWidth?: number; class?: string } = $props();
</script>

<svg
  xmlns="http://www.w3.org/2000/svg"
  width={size}
  height={size}
  viewBox="0 0 24 24"
  fill="none"
  stroke="currentColor"
  stroke-width={strokeWidth}
  stroke-linecap="round"
  stroke-linejoin="round"
  class={className}
  aria-hidden="true"
>
  {#each ICON_PATHS[name] as d}
    <path {d} />
  {/each}
</svg>
