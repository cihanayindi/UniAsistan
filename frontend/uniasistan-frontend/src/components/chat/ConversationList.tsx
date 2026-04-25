'use client';

import { useEffect, useState, useCallback } from 'react';
import { usePathname, useRouter } from 'next/navigation';
import { listConversationsApi, deleteConversationApi, pinConversationApi } from '@/lib/api';
import { ConversationItem } from './ConversationItem';
import type { ConversationRead } from '@/lib/types';

interface Props {
  refreshTrigger?: number;
}

export function ConversationList({ refreshTrigger }: Props) {
  const pathname = usePathname();
  const router = useRouter();
  const [conversations, setConversations] = useState<ConversationRead[]>([]);
  const [pinError, setPinError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const data = await listConversationsApi();
      setConversations(data);
    } catch {
      // silently fail — user may have logged out
    }
  }, []);

  useEffect(() => {
    load();
  }, [load, refreshTrigger, pathname]);

  async function handleDelete(id: number) {
    try {
      await deleteConversationApi(id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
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
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Bir hata oluştu.';
      setPinError(msg);
      setTimeout(() => setPinError(null), 3000);
    }
  }

  const pinned = conversations.filter((c) => c.is_pinned);
  const unpinned = conversations.filter((c) => !c.is_pinned);

  if (conversations.length === 0) {
    return <p className="px-3 py-4 text-xs text-muted">Henüz konuşma yok.</p>;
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
