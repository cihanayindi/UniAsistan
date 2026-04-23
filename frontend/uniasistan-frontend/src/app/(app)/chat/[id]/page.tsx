'use client';

import { useEffect, useState, useCallback, useRef } from 'react';
import { use } from 'react';
import { listMessagesApi, streamMessageApi, renameConversationApi, listUnitsApi } from '@/lib/api';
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

  const [messages, setMessages] = useState<MessageRead[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [unitGroups, setUnitGroups] = useState<UnitGroup[]>([]);
  const [unitFilter, setUnitFilter] = useState<string | null>(null);
  const initialSentRef = useRef(false);

  const loadMessages = useCallback(async () => {
    try {
      const data = await listMessagesApi(convId);
      setMessages(data);
    } catch {
      // ignore
    }
  }, [convId]);

  useEffect(() => {
    listUnitsApi().then(setUnitGroups).catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    setMessages([]);
    initialSentRef.current = false;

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

  async function handleSend(content: string, filterOverride?: string | null) {
    const activeFilter = filterOverride !== undefined ? filterOverride : unitFilter;
    const isFirstMessage = messages.length === 0;

    const userMsg: MessageRead = {
      id: Date.now(),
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
      for await (const event of streamMessageApi(convId, content, activeFilter)) {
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
    } catch {
      setMessages((prev) => prev.filter((m) => m.id !== STREAMING_ID));
    } finally {
      setIsStreaming(false);
    }
  }

  return (
    <div className="flex h-full flex-col">
      <MessageList messages={messages} isStreaming={isStreaming} />
      <ChatInput
        onSend={handleSend}
        disabled={isStreaming}
        unitGroups={unitGroups}
        unitFilter={unitFilter}
        onUnitFilterChange={setUnitFilter}
      />
    </div>
  );
}
