'use client';

import { useEffect, useRef } from 'react';
import { MessageBubble } from './MessageBubble';
import type { MessageRead } from '@/lib/types';

interface Props {
  messages: MessageRead[];
  isStreaming?: boolean;
  onRegenerate?: (content: string) => void;
}

export function MessageList({ messages, isStreaming = false, onRegenerate }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, isStreaming]);

  // Also scroll as streaming content grows
  const lastMsg = messages[messages.length - 1];
  useEffect(() => {
    if (isStreaming) {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lastMsg?.content]);

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6">
      <div className="mx-auto max-w-2xl space-y-6">
        {messages.map((msg, index) => {
          let regenerateCallback: (() => void) | undefined;
          if (!isStreaming && onRegenerate && msg.role === 'assistant' && msg.id !== -1) {
            const prevUserMsg = messages.slice(0, index).reverse().find((m) => m.role === 'user');
            if (prevUserMsg) {
              regenerateCallback = () => onRegenerate(prevUserMsg.content);
            }
          }
          return (
            <MessageBubble
              key={msg.id}
              message={msg}
              isStreaming={isStreaming && msg.id === -1}
              onRegenerate={regenerateCallback}
            />
          );
        })}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
