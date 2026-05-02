import type {
  ConversationRead,
  MessageRead,
  TokenResponse,
  UnitGroup,
  UserRead,
} from '@/lib/types';

const BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000/api/v1';

export class NotFoundError extends Error {
  constructor(message = 'Not found') {
    super(message);
    this.name = 'NotFoundError';
  }
}

async function apiFetch<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token =
    typeof window !== 'undefined' ? localStorage.getItem('token') : null;

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(options.headers as Record<string, string>),
  };

  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  const res = await fetch(`${BASE_URL}${path}`, { ...options, headers });

  if (res.status === 401) {
    if (typeof window !== 'undefined') {
      localStorage.removeItem('token');
      window.location.href = '/login';
    }
    throw new Error('Unauthorized');
  }

  if (res.status === 404) {
    const err = await res.json().catch(() => ({ detail: 'Not found' }));
    throw new NotFoundError(err.detail ?? 'Not found');
  }

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? 'Unknown error');
  }

  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

// Auth
export async function loginApi(
  email: string,
  password: string
): Promise<TokenResponse> {
  const body = new URLSearchParams({ username: email, password });
  return apiFetch<TokenResponse>('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: body.toString(),
  });
}

export async function registerApi(
  email: string,
  full_name: string,
  password: string,
  role: string = 'student'
): Promise<UserRead> {
  return apiFetch<UserRead>('/auth/register', {
    method: 'POST',
    body: JSON.stringify({ email, full_name, password, role }),
  });
}

export async function getMeApi(): Promise<UserRead> {
  return apiFetch<UserRead>('/users/me');
}

export async function updateMeApi(data: {
  full_name?: string;
  email?: string;
  password?: string;
  role?: string;
}): Promise<UserRead> {
  return apiFetch<UserRead>('/users/me', {
    method: 'PUT',
    body: JSON.stringify(data),
  });
}

// Conversations
export async function listConversationsApi(): Promise<ConversationRead[]> {
  return apiFetch<ConversationRead[]>('/conversations');
}

export async function searchConversationsApi(q: string): Promise<ConversationRead[]> {
  return apiFetch<ConversationRead[]>(`/conversations/search?q=${encodeURIComponent(q)}`);
}

export async function createConversationApi(
  title = 'New Conversation'
): Promise<ConversationRead> {
  return apiFetch<ConversationRead>('/conversations', {
    method: 'POST',
    body: JSON.stringify({ title }),
  });
}

export async function deleteConversationApi(id: number): Promise<void> {
  return apiFetch<void>(`/conversations/${id}`, { method: 'DELETE' });
}

export async function renameConversationApi(
  id: number,
  title: string
): Promise<ConversationRead> {
  return apiFetch<ConversationRead>(`/conversations/${id}`, {
    method: 'PUT',
    body: JSON.stringify({ title }),
  });
}

export async function submitFeedbackApi(
  convId: number,
  msgId: number,
  rating: 'thumbs_up' | 'thumbs_down',
  reason?: string,
): Promise<{ rating: string | null; reason: string | null }> {
  return apiFetch(`/conversations/${convId}/messages/${msgId}/feedback`, {
    method: 'POST',
    body: JSON.stringify({ rating, reason: reason ?? null }),
  });
}

export async function pinConversationApi(
  id: number,
  isPinned: boolean
): Promise<ConversationRead> {
  return apiFetch<ConversationRead>(`/conversations/${id}/pin`, {
    method: 'PATCH',
    body: JSON.stringify({ is_pinned: isPinned }),
  });
}

// Messages
export async function listMessagesApi(convId: number): Promise<MessageRead[]> {
  return apiFetch<MessageRead[]>(`/conversations/${convId}/messages`);
}

export async function sendMessageApi(
  convId: number,
  content: string
): Promise<MessageRead[]> {
  return apiFetch<MessageRead[]>(`/conversations/${convId}/messages`, {
    method: 'POST',
    body: JSON.stringify({ content }),
  });
}

// Streaming messages
export interface StreamEvent {
  token?: string;
  done?: boolean;
  message_id?: number;
  sources?: unknown;
}

export async function* streamMessageApi(
  convId: number,
  content: string,
  unitFilter?: string | null,
  bypassCache?: boolean,
): AsyncGenerator<StreamEvent> {
  const token =
    typeof window !== 'undefined' ? localStorage.getItem('token') : null;

  const res = await fetch(`${BASE_URL}/conversations/${convId}/messages/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({
      content,
      unit_filter: unitFilter ?? null,
      bypass_cache: bypassCache ?? false,
    }),
  });

  if (res.status === 401) {
    if (typeof window !== 'undefined') {
      localStorage.removeItem('token');
      window.location.href = '/login';
    }
    throw new Error('Unauthorized');
  }

  if (res.status === 404) throw new NotFoundError('Conversation not found');

  if (res.status === 429) {
    const err = await res.json().catch(() => ({ detail: 'Yeniden oluşturma limiti aşıldı.' }));
    throw new Error(err.detail ?? 'Yeniden oluşturma limiti aşıldı.');
  }

  if (!res.ok || !res.body) throw new Error('Stream failed');

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      if (line.startsWith('data: ')) {
        const raw = line.slice(6).trim();
        if (raw) yield JSON.parse(raw) as StreamEvent;
      }
    }
  }
}

// Units
export async function listUnitsApi(): Promise<UnitGroup[]> {
  return apiFetch<UnitGroup[]>('/units');
}

// Sources
export async function getSourcesCatalogApi(): Promise<Record<string, string[]>> {
  return apiFetch<Record<string, string[]>>('/sources/catalog');
}

export async function listSourcesApi(params: {
  unitType?: string;
  unitName?: string;
  search?: string;
  skip?: number;
  limit?: number;
}): Promise<{ total: number; items: SourceDoc[] }> {
  const qs = new URLSearchParams();
  if (params.unitType) qs.set('unit_type', params.unitType);
  if (params.unitName) qs.set('unit_name', params.unitName);
  if (params.search) qs.set('search', params.search);
  if (params.skip !== undefined) qs.set('skip', String(params.skip));
  if (params.limit !== undefined) qs.set('limit', String(params.limit));
  const q = qs.toString();
  return apiFetch<{ total: number; items: SourceDoc[] }>(`/sources${q ? `?${q}` : ''}`);
}

export interface SourceDoc {
  unit_type: string;
  unit_name: string;
  link_text: string;
  source_url: string;
  file_type: string;
}
