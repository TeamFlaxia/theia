<script lang="ts">
let { size = 34 }: { size?: number } = $props();
</script>

<svg
  xmlns="http://www.w3.org/2000/svg"
  width={size}
  height={size}
  viewBox="0 0 64 64"
  role="img"
  aria-label="Theia"
>
  <defs>
    <linearGradient id="theia-mark-gradient" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#60a5fa" />
      <stop offset="0.62" stop-color="#1d4ed8" />
      <stop offset="1" stop-color="#14337a" />
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="17" fill="url(#theia-mark-gradient)" />
  <circle cx="32" cy="32" r="15.5" fill="none" stroke="#fff" stroke-opacity="0.9" stroke-width="2.6" />
  <circle cx="32" cy="32" r="5.5" fill="#fff" />
  <g stroke="#fff" stroke-opacity="0.72" stroke-width="2.2" stroke-linecap="round">
    <path d="M32 9.5v5" />
    <path d="M32 49.5v5" />
    <path d="M9.5 32h5" />
    <path d="M49.5 32h5" />
    <path d="M16.2 16.2l3.6 3.6" />
    <path d="M44.2 44.2l3.6 3.6" />
    <path d="M47.8 16.2l-3.6 3.6" />
    <path d="M19.8 44.2l-3.6 3.6" />
  </g>
</svg>
