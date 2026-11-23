let counter = 0;

/** ブラウザでも Node でも動く短い ID。 */
export function createId(prefix = 'id'): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi && typeof cryptoApi.randomUUID === 'function') {
    return `${prefix}_${cryptoApi.randomUUID().replaceAll('-', '').slice(0, 16)}`;
  }
  counter += 1;
  return `${prefix}_${Date.now().toString(36)}${counter.toString(36)}`;
}
