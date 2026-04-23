'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { createConversationApi } from '@/lib/api';
import { ChatInput } from '@/components/chat/ChatInput';

export default function ChatLandingPage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);

  async function handleSend(content: string) {
    setLoading(true);
    try {
      const conv = await createConversationApi(content.slice(0, 60));
      // Store the initial message so the conversation page can auto-send it
      sessionStorage.setItem('pendingMessage', content);
      router.push(`/chat/${conv.id}`);
    } catch {
      setLoading(false);
    }
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-1 flex-col items-center justify-center px-4 text-center">
        <h1 className="text-2xl font-semibold tracking-tight">
          UniAsistan&apos;a Hoş Geldiniz
        </h1>
        <p className="mt-2 max-w-sm text-sm text-muted">
          Üniversite belgelerine dayalı sorularınızı yanıtlıyorum.
          Bir soru yazarak başlayın.
        </p>
      </div>
      <ChatInput onSend={handleSend} disabled={loading} />
    </div>
  );
}
