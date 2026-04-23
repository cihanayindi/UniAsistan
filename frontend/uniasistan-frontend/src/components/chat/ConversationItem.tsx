'use client';

import Link from 'next/link';
import { useState } from 'react';
import type { ConversationRead } from '@/lib/types';

interface Props {
  conversation: ConversationRead;
  isActive: boolean;
  onDelete: (id: number) => void;
}

export function ConversationItem({ conversation, isActive, onDelete }: Props) {
  const [hovered, setHovered] = useState(false);

  function handleDelete(e: React.MouseEvent) {
    e.preventDefault();
    e.stopPropagation();
    const confirmed = window.confirm(
      `"${conversation.title}" konuşmasını silmek istiyor musunuz?`
    );
    if (confirmed) onDelete(conversation.id);
  }

  return (
    <Link
      href={`/chat/${conversation.id}`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className={`group flex items-center justify-between gap-2 rounded-lg px-3 py-2 text-sm transition-colors ${
        isActive
          ? 'bg-[var(--border)] text-foreground'
          : 'text-muted hover:bg-[var(--surface)] hover:text-foreground'
      }`}
    >
      <span className="truncate">{conversation.title}</span>
      {hovered && (
        <button
          onClick={handleDelete}
          className="shrink-0 rounded p-0.5 text-muted hover:text-red-500 transition-colors"
          aria-label="Konuşmayı sil"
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
            <polyline points="3 6 5 6 21 6" />
            <path d="M19 6l-1 14H6L5 6" />
            <path d="M10 11v6M14 11v6" />
            <path d="M9 6V4h6v2" />
          </svg>
        </button>
      )}
    </Link>
  );
}
