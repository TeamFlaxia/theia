import { createId } from '../core/ids.ts';
import type { ChatMessage, SwarmMeta } from '../core/types.ts';
import { streamChat } from './client.ts';

export interface Conversation {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

interface Persisted {
  conversations: Conversation[];
  activeId: string | null;
}

const STORAGE_KEY = 'theia.conversations.v1';
const NEW_CHAT_TITLE = 'New chat';
// Avoid depending on $app/environment: the store only needs to know whether a
// persistent browser store exists.
const hasStorage = typeof window !== 'undefined' && typeof localStorage !== 'undefined';

function isConversation(value: unknown): value is Conversation {
  if (!value || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;
  return (
    typeof record.id === 'string' &&
    typeof record.title === 'string' &&
    Array.isArray(record.messages) &&
    typeof record.createdAt === 'number' &&
    typeof record.updatedAt === 'number'
  );
}

class ChatStore {
  conversations = $state<Conversation[]>([]);
  activeId = $state<string | null>(null);
  streaming = $state(false);
  meta = $state<SwarmMeta | null>(null);
  error = $state<string | null>(null);
  ready = $state(false);

  private controller: AbortController | null = null;

  constructor() {
    if (hasStorage) this.load();
  }

  get active(): Conversation | null {
    return this.conversations.find((conversation) => conversation.id === this.activeId) ?? null;
  }

  get messages(): ChatMessage[] {
    return this.active?.messages ?? [];
  }

  get busy(): boolean {
    return this.streaming;
  }

  load(): void {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Persisted;
        if (Array.isArray(parsed.conversations)) {
          this.conversations = parsed.conversations.filter(isConversation);
        }
        if (
          typeof parsed.activeId === 'string' &&
          this.conversations.some((c) => c.id === parsed.activeId)
        ) {
          this.activeId = parsed.activeId;
        } else if (this.conversations.length > 0) {
          this.activeId = this.conversations[0].id;
        }
      }
    } catch {
      // Corrupt storage should never block the app.
    }
    this.ready = true;
  }

  persist(): void {
    if (!hasStorage) return;
    try {
      const payload: Persisted = {
        conversations: this.conversations,
        activeId: this.activeId,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Quota / private mode: ignore.
    }
  }

  newChat(): string {
    this.abort();
    const now = Date.now();
    const conversation: Conversation = {
      id: createId('conv'),
      title: NEW_CHAT_TITLE,
      messages: [],
      createdAt: now,
      updatedAt: now,
    };
    this.conversations = [conversation, ...this.conversations];
    this.activeId = conversation.id;
    this.meta = null;
    this.error = null;
    this.persist();
    return conversation.id;
  }

  select(id: string): void {
    this.abort();
    this.activeId = id;
    this.meta = null;
    this.error = null;
    this.persist();
  }

  remove(id: string): void {
    this.abort();
    this.conversations = this.conversations.filter((conversation) => conversation.id !== id);
    if (this.activeId === id) {
      this.activeId = this.conversations[0]?.id ?? null;
      this.meta = null;
    }
    this.persist();
  }

  clearAll(): void {
    this.abort();
    this.conversations = [];
    this.activeId = null;
    this.meta = null;
    this.error = null;
    this.persist();
  }

  abort(): void {
    this.controller?.abort();
    this.controller = null;
    this.streaming = false;
  }

  async send(text: string): Promise<void> {
    const content = text.trim();
    if (!content || this.streaming) return;

    let conversation = this.active;
    if (!conversation) {
      this.newChat();
      conversation = this.active;
    }
    if (!conversation) return;

    const userMessage: ChatMessage = {
      id: createId('msg'),
      role: 'user',
      content,
      createdAt: Date.now(),
    };
    const assistantMessage: ChatMessage = {
      id: createId('msg'),
      role: 'assistant',
      content: '',
      createdAt: Date.now(),
    };

    conversation.messages.push(userMessage, assistantMessage);
    // Read the proxied message back out of the $state array so streaming
    // mutations notify the UI (a raw reference would bypass the proxy).
    const assistant = conversation.messages[conversation.messages.length - 1];
    if (conversation.title === NEW_CHAT_TITLE) {
      conversation.title = content.replace(/\s+/g, ' ').slice(0, 48);
    }
    conversation.updatedAt = Date.now();
    this.conversations = [...this.conversations];

    const requestMessages = conversation.messages
      .slice(0, -1)
      .map(({ role, content: messageContent }) => ({ role, content: messageContent }));

    this.streaming = true;
    this.error = null;
    this.controller = new AbortController();

    try {
      await streamChat(
        requestMessages,
        {
          onMeta: (meta) => {
            this.meta = meta;
          },
          onToken: (token) => {
            assistant.content += token;
            this.conversations = [...this.conversations];
          },
          onDone: () => {
            this.streaming = false;
          },
          onError: (message) => {
            this.error = message;
          },
        },
        this.controller.signal,
      );
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return;
      if (error instanceof Error && error.name === 'AbortError') return;
      this.error = error instanceof Error ? error.message : String(error);
    } finally {
      this.streaming = false;
      conversation.updatedAt = Date.now();
      this.persist();
      this.controller = null;
    }
  }
}

export const chat = new ChatStore();
