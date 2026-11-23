// Theia is a SPA: the static host only serves the shell, and every data call
// goes through the portable /api handler. This keeps the UI deployable on any
// static host.
export const ssr = false;
export const prerender = false;
