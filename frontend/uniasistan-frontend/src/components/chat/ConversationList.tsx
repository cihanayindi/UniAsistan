'use client';

import { useEffect, useState, useCallback } from 'react';
import { usePathname, useRouter } from 'next/navigation';
import { listConversationsApi, deleteConversationApi } from '@/lib/api';
import { ConversationItem } from './ConversationItem';
import type { ConversationRead } from '@/lib/types';

interface Props {
  refreshTrigger?: number;
}

export function ConversationList({ refreshTrigger }: Props) {
  const pathname = usePathname();
  const router = useRouter();
  const [conversations, setConversations] = useState<ConversationRead[]>([]);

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

  if (conversations.length === 0) {
    return (
      <p className="px-3 py-4 text-xs text-muted">Henüz konuşma yok.</p>
    );
  }

  return (
    <div className="flex flex-col gap-0.5">
      {conversations.map((conv) => (
        <ConversationItem
          key={conv.id}
          conversation={conv}
          isActive={pathname === `/chat/${conv.id}`}
          onDelete={handleDelete}
        />
      ))}
    </div>
  );
}
