'use client';

import { useEffect, useState, useCallback, useRef } from 'react';
import { use } from 'react';
import { useRouter } from 'next/navigation';
import {
  listMessagesApi,
  streamMessageApi,
  renameConversationApi,
  listUnitsApi,
  createConversationApi,
  NotFoundError,
} from '@/lib/api';
import { MessageList } from '@/components/chat/MessageList';
import { ChatInput } from '@/components/chat/ChatInput';
import type { MessageRead, UnitGroup } from '@/lib/types';

interface Props {
  params: Promise<{ id: string }>;
}

const STREAMING_ID = -1;

export default function ConversationPage({ params }: Props) {
  const { id } = use(params);
  const convId = Number(id);
  const router = useRouter();

  const [messages, setMessages] = useState<MessageRead[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [unitGroups, setUnitGroups] = useState<UnitGroup[]>([]);
  const [unitFilter, setUnitFilter] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const initialSentRef = useRef(false);
  const redirectingRef = useRef(false);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 3000);
    return () => clearTimeout(t);
  }, [toast]);

  const handleInvalidConversation = useCallback(async () => {
    if (redirectingRef.current) return;
    redirectingRef.current = true;
    try {
      const newConv = await createConversationApi();
      setToast('Yeni sohbet başlatıldı');
      router.replace(`/chat/${newConv.id}`);
    } catch {
      router.replace('/chat');
    }
  }, [router]);

  const loadMessages = useCallback(async () => {
    try {
      const data = await listMessagesApi(convId);
      setMessages(data);
    } catch (e) {
      if (e instanceof NotFoundError) handleInvalidConversation();
    }
  }, [convId, handleInvalidConversation]);

  useEffect(() => {
    listUnitsApi().then(setUnitGroups).catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    setMessages([]);
    initialSentRef.current = false;
    redirectingRef.current = false;

    loadMessages().then(() => {
      if (cancelled) return;
      const pending = sessionStorage.getItem('pendingMessage');
      const pendingFilter = sessionStorage.getItem('pendingUnitFilter');
      if (pending && !initialSentRef.current) {
        initialSentRef.current = true;
        sessionStorage.removeItem('pendingMessage');
        const filter = pendingFilter || null;
        sessionStorage.removeItem('pendingUnitFilter');
        if (filter) setUnitFilter(filter);
        handleSend(pending, filter);
      }
    });

    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [convId]);

  async function handleSend(content: string, filterOverride?: string | null, bypassCache = false) {
    const activeFilter = filterOverride !== undefined ? filterOverride : unitFilter;
    const isFirstMessage = messages.length === 0;

    const tempUserId = Date.now();
    const userMsg: MessageRead = {
      id: tempUserId,
      conversation_id: convId,
      role: 'user',
      content,
      sources: null,
      created_at: new Date().toISOString(),
    };
    const streamingPlaceholder: MessageRead = {
      id: STREAMING_ID,
      conversation_id: convId,
      role: 'assistant',
      content: '',
      sources: null,
      created_at: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, userMsg, streamingPlaceholder]);
    setIsStreaming(true);

    try {
      if (isFirstMessage) {
        renameConversationApi(convId, content.slice(0, 60)).catch(() => {});
      }

      let fullContent = '';
      for await (const event of streamMessageApi(convId, content, activeFilter, bypassCache)) {
        if (event.token) {
          fullContent += event.token;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === STREAMING_ID ? { ...m, content: fullContent } : m
            )
          );
        } else if (event.done) {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === STREAMING_ID
                ? {
                    ...m,
                    id: event.message_id ?? STREAMING_ID,
                    content: fullContent,
                    sources: (event.sources as MessageRead['sources']) ?? null,
                  }
                : m
            )
          );
        }
      }
    } catch (e) {
      if (bypassCache) {
        setMessages((prev) => prev.filter((m) => m.id !== STREAMING_ID && m.id !== tempUserId));
      } else {
        setMessages((prev) => prev.filter((m) => m.id !== STREAMING_ID));
      }
      if (e instanceof NotFoundError) handleInvalidConversation();
      else if (e instanceof Error && e.message !== 'Stream failed') setToast(e.message);
    } finally {
      setIsStreaming(false);
    }
  }

  function handleRegenerate(content: string) {
    handleSend(content, undefined, true);
  }

  return (
    <div className="flex h-full flex-col">
      <MessageList messages={messages} isStreaming={isStreaming} onRegenerate={handleRegenerate} />
      <ChatInput
        onSend={handleSend}
        disabled={isStreaming}
        unitGroups={unitGroups}
        unitFilter={unitFilter}
        onUnitFilterChange={setUnitFilter}
      />
      {toast && (
        <div className="fixed bottom-6 right-6 z-50 rounded-lg bg-[var(--foreground)] px-4 py-2 text-sm text-[var(--background)] shadow-lg">
          {toast}
        </div>
      )}
    </div>
  );
}
