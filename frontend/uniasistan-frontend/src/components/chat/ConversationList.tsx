'use client';

import { useEffect, useState, useCallback, useRef } from 'react';
import { usePathname, useRouter } from 'next/navigation';
import { listConversationsApi, deleteConversationApi, pinConversationApi, searchConversationsApi } from '@/lib/api';
import { ConversationItem } from './ConversationItem';
import type { ConversationRead } from '@/lib/types';

interface Props {
  refreshTrigger?: number;
  searchQuery?: string;
}

export function ConversationList({ refreshTrigger, searchQuery = '' }: Props) {
  const pathname = usePathname();
  const router = useRouter();
  const [conversations, setConversations] = useState<ConversationRead[]>([]);
  const [searchResults, setSearchResults] = useState<ConversationRead[] | null>(null);
  const [pinError, setPinError] = useState<string | null>(null);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const load = useCallback(async () => {
    try {
      const data = await listConversationsApi();
      setConversations(data);
    } catch {
      // silently fail
    }
  }, []);

  useEffect(() => {
    load();
  }, [load, refreshTrigger, pathname]);

  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current);

    if (!searchQuery.trim()) {
      setSearchResults(null);
      return;
    }

    debounceRef.current = setTimeout(async () => {
      try {
        const data = await searchConversationsApi(searchQuery.trim());
        setSearchResults(data);
      } catch {
        setSearchResults([]);
      }
    }, 300);

    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [searchQuery]);

  async function handleDelete(id: number) {
    try {
      await deleteConversationApi(id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (searchResults) setSearchResults((prev) => prev?.filter((c) => c.id !== id) ?? null);
      if (pathname === `/chat/${id}`) {
        router.push('/chat');
      }
    } catch {
      // ignore
    }
  }

  async function handlePin(id: number, isPinned: boolean) {
    try {
      const updated = await pinConversationApi(id, isPinned);
      setConversations((prev) => prev.map((c) => (c.id === id ? updated : c)));
      if (searchResults) setSearchResults((prev) => prev?.map((c) => (c.id === id ? updated : c)) ?? null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Bir hata oluştu.';
      setPinError(msg);
      setTimeout(() => setPinError(null), 3000);
    }
  }

  const isSearching = searchQuery.trim().length > 0;
  const displayList = isSearching ? (searchResults ?? []) : conversations;
  const pinned = isSearching ? [] : displayList.filter((c) => c.is_pinned);
  const unpinned = isSearching ? displayList : displayList.filter((c) => !c.is_pinned);

  if (!isSearching && conversations.length === 0) {
    return <p className="px-3 py-4 text-xs text-muted">Henüz konuşma yok.</p>;
  }

  if (isSearching && searchResults !== null && searchResults.length === 0) {
    return <p className="px-3 py-4 text-xs text-muted">Sonuç bulunamadı.</p>;
  }

  return (
    <div className="flex flex-col gap-0.5">
      {pinError && (
        <div className="mx-1 mb-1 rounded-md bg-red-500/10 px-3 py-1.5 text-xs text-red-500">
          {pinError}
        </div>
      )}

      {pinned.length > 0 && (
        <>
          <p className="px-3 pt-1 pb-0.5 text-xs font-medium text-muted">Sabitlenmiş</p>
          {pinned.map((conv) => (
            <ConversationItem
              key={conv.id}
              conversation={conv}
              isActive={pathname === `/chat/${conv.id}`}
              onDelete={handleDelete}
              onPin={handlePin}
            />
          ))}
          {unpinned.length > 0 && (
            <div className="my-1 mx-2 border-t border-[var(--border)]" />
          )}
        </>
      )}

      {unpinned.map((conv) => (
        <ConversationItem
          key={conv.id}
          conversation={conv}
          isActive={pathname === `/chat/${conv.id}`}
          onDelete={handleDelete}
          onPin={handlePin}
        />
      ))}
    </div>
  );
}
