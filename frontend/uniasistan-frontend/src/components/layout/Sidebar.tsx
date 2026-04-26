'use client';

import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { ConversationList } from '@/components/chat/ConversationList';
import { UserMenu } from './UserMenu';

interface Props {
  open: boolean;
  onClose: () => void;
  desktopOpen?: boolean;
  onDesktopToggle?: () => void;
  refreshTrigger?: number;
}

export function Sidebar({ open, onClose, desktopOpen = true, onDesktopToggle, refreshTrigger }: Props) {
  const router = useRouter();
  const [searchQuery, setSearchQuery] = useState('');

  function handleNewChat() {
    router.push('/chat');
    onClose();
  }

  return (
    <aside
      className={`fixed inset-y-0 left-0 z-30 flex w-64 flex-col border-r border-[var(--border)] bg-[var(--surface)] transition-all duration-200
        ${open ? 'translate-x-0' : '-translate-x-full'}
        lg:relative lg:translate-x-0
        ${desktopOpen ? 'lg:w-64 lg:opacity-100' : 'lg:w-0 lg:overflow-hidden lg:opacity-0 lg:border-r-0'}
      `}
    >
      {/* Header */}
      <div className="flex h-14 shrink-0 items-center justify-between border-b border-[var(--border)] px-4">
        <Link
          href="/chat"
          className="text-sm font-semibold tracking-tight hover:opacity-80 transition-opacity"
          onClick={onClose}
        >
          UniAsistan
        </Link>
        <div className="flex items-center gap-1">
          {/* Desktop collapse button */}
          <button
            onClick={onDesktopToggle}
            className="hidden lg:flex rounded-lg p-1.5 text-muted hover:bg-[var(--border)] transition-colors"
            title="Kenar çubuğunu kapat"
            aria-label="Kenar çubuğunu kapat"
          >
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
              <line x1="9" y1="3" x2="9" y2="21" />
            </svg>
          </button>
          {/* New chat button */}
          <button
            onClick={handleNewChat}
            className="rounded-lg p-1.5 text-muted hover:bg-[var(--border)] transition-colors"
            title="Yeni konuşma"
            aria-label="Yeni konuşma"
          >
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="12" y1="5" x2="12" y2="19" />
              <line x1="5" y1="12" x2="19" y2="12" />
            </svg>
          </button>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto p-2">
        <div className="mb-2 px-1">
          <div className="relative">
            <svg
              xmlns="http://www.w3.org/2000/svg"
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="absolute left-2.5 top-1/2 -translate-y-1/2 text-muted pointer-events-none"
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Ara..."
              className="w-full rounded-md border border-[var(--border)] bg-transparent py-1.5 pl-7 pr-7 text-xs text-foreground placeholder:text-muted focus:outline-none focus:ring-1 focus:ring-[var(--border)]"
            />
            {searchQuery && (
              <button
                onClick={() => setSearchQuery('')}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-muted hover:text-foreground"
                aria-label="Aramayı temizle"
              >
                <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="18" y1="6" x2="6" y2="18" />
                  <line x1="6" y1="6" x2="18" y2="18" />
                </svg>
              </button>
            )}
          </div>
        </div>
        {!searchQuery && <p className="mb-1 px-3 text-xs font-medium text-muted">Konuşmalar</p>}
        <ConversationList refreshTrigger={refreshTrigger} searchQuery={searchQuery} />
      </nav>

      {/* Sources link */}
      <div className="border-t border-[var(--border)] px-2 py-2">
        <Link
          href="/sources"
          onClick={onClose}
          className="flex items-center gap-2 rounded-lg px-3 py-2 text-sm text-muted hover:bg-[var(--border)] hover:text-foreground transition-colors"
        >
          <svg
            xmlns="http://www.w3.org/2000/svg"
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
            <polyline points="14 2 14 8 20 8" />
          </svg>
          Kaynaklar
        </Link>
      </div>

      {/* Footer */}
      <div className="border-t border-[var(--border)] p-3">
        <UserMenu />
      </div>
    </aside>
  );
}
