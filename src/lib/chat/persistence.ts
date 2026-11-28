/**
 * localStorage から読み出した会話の検証。
 * 破損したエントリで ChatMessage の描画 (content.split) が落ちないよう、
 * ストアへ渡す前に完全な会話だけを通す。
 */

import type { ChatMessage, Role } from '../core/types.ts';

export interface Conversation {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

export interface Persisted {
  conversations: Conversation[];
  activeId: string | null;
}

export const STORAGE_KEY = 'theia.conversations.v1';

const SAFE_ID = /^[A-Za-z0-9_.:-]{1,128}$/;
const MAX_TITLE_CHARS = 200;
const MAX_CONTENT_CHARS = 64_000;
const MAX_MESSAGES = 64;

function isRole(value: unknown): value is Role {
  return value === 'system' || value === 'user' || value === 'assistant';
}

function isMessage(value: unknown): value is ChatMessage {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  if (!isRole(record.role)) return false;
  if (typeof record.content !== 'string' || record.content.length > MAX_CONTENT_CHARS) return false;
  if (record.id !== undefined && (typeof record.id !== 'string' || !SAFE_ID.test(record.id))) {
    return false;
  }
  if (
    record.createdAt !== undefined &&
    (typeof record.createdAt !== 'number' || !Number.isFinite(record.createdAt))
  ) {
    return false;
  }
  return true;
}

/** 1 件でも不正なメッセージを持つ会話は捨てる（部分表示でクラッシュしないため）。 */
export function isConversation(value: unknown): value is Conversation {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  if (typeof record.id !== 'string' || !SAFE_ID.test(record.id)) return false;
  if (typeof record.title !== 'string' || record.title.length > MAX_TITLE_CHARS) return false;
  if (!Array.isArray(record.messages) || record.messages.length > MAX_MESSAGES) return false;
  if (!record.messages.every(isMessage)) return false;
  if (
    typeof record.createdAt !== 'number' ||
    !Number.isFinite(record.createdAt) ||
    typeof record.updatedAt !== 'number' ||
    !Number.isFinite(record.updatedAt)
  ) {
    return false;
  }
  return true;
}

/** 壊れた JSON / 不正な会話は例外にせず空の状態として返す。 */
export function parsePersisted(raw: string | null | undefined): Persisted {
  const empty: Persisted = { conversations: [], activeId: null };
  if (!raw) return empty;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return empty;
    const record = parsed as Record<string, unknown>;
    const conversations = Array.isArray(record.conversations)
      ? record.conversations.filter(isConversation)
      : [];
    const activeId =
      typeof record.activeId === 'string' &&
      SAFE_ID.test(record.activeId) &&
      conversations.some((conversation) => conversation.id === record.activeId)
        ? record.activeId
        : (conversations[0]?.id ?? null);
    return { conversations, activeId };
  } catch {
    return empty;
  }
}
