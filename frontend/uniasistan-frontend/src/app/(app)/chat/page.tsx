'use client';

import { useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { createConversationApi, listUnitsApi } from '@/lib/api';
import { ChatInput } from '@/components/chat/ChatInput';
import type { UnitGroup } from '@/lib/types';

export default function ChatLandingPage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [unitGroups, setUnitGroups] = useState<UnitGroup[]>([]);
  const [unitFilter, setUnitFilter] = useState<string | null>(null);

  useEffect(() => {
    listUnitsApi().then(setUnitGroups).catch(() => {});
  }, []);

  async function handleSend(content: string) {
    setLoading(true);
    try {
      const conv = await createConversationApi(content.slice(0, 60));
      sessionStorage.setItem('pendingMessage', content);
      if (unitFilter) {
        sessionStorage.setItem('pendingUnitFilter', unitFilter);
      }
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
      <ChatInput
        onSend={handleSend}
        disabled={loading}
        unitGroups={unitGroups}
        unitFilter={unitFilter}
        onUnitFilterChange={setUnitFilter}
      />
    </div>
  );
}
