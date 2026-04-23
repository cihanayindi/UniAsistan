'use client';

import { useEffect, useState, useCallback, useRef } from 'react';
import { use } from 'react';
import { listMessagesApi, streamMessageApi, renameConversationApi } from '@/lib/api';
import { MessageList } from '@/components/chat/MessageList';
import { ChatInput } from '@/components/chat/ChatInput';
import type { MessageRead } from '@/lib/types';

interface Props {
  params: Promise<{ id: string }>;
}

const STREAMING_ID = -1; // sentinel id for the in-progress assistant message

export default function ConversationPage({ params }: Props) {
  const { id } = use(params);
  const convId = Number(id);

  const [messages, setMessages] = useState<MessageRead[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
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
    let cancelled = false;
    setMessages([]);
    initialSentRef.current = false;

    loadMessages().then(() => {
      if (cancelled) return;
      const pending = sessionStorage.getItem('pendingMessage');
      if (pending && !initialSentRef.current) {
        initialSentRef.current = true;
        sessionStorage.removeItem('pendingMessage');
        handleSend(pending);
      }
    });

    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [convId]);

  async function handleSend(content: string) {
    const isFirstMessage = messages.length === 0;

    // Show user message immediately
    const userMsg: MessageRead = {
      id: Date.now(),
      conversation_id: convId,
      role: 'user',
      content,
      sources: null,
      created_at: new Date().toISOString(),
    };
    // Placeholder for streaming assistant response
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
      for await (const event of streamMessageApi(convId, content)) {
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
      // Remove placeholder on error
      setMessages((prev) => prev.filter((m) => m.id !== STREAMING_ID));
    } finally {
      setIsStreaming(false);
    }
  }

  return (
    <div className="flex h-full flex-col">
      <MessageList messages={messages} isStreaming={isStreaming} />
      <ChatInput onSend={handleSend} disabled={isStreaming} />
    </div>
  );
}
