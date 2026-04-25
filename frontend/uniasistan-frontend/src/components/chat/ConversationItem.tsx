'use client';

import Link from 'next/link';
import { useState } from 'react';
import type { ConversationRead } from '@/lib/types';

interface Props {
  conversation: ConversationRead;
  isActive: boolean;
  onDelete: (id: number) => void;
  onPin: (id: number, isPinned: boolean) => void;
}

export function ConversationItem({ conversation, isActive, onDelete, onPin }: Props) {
  const [hovered, setHovered] = useState(false);

  function handleDelete(e: React.MouseEvent) {
    e.preventDefault();
    e.stopPropagation();
    const confirmed = window.confirm(
      `"${conversation.title}" konuşmasını silmek istiyor musunuz?`
    );
    if (confirmed) onDelete(conversation.id);
  }

  function handlePin(e: React.MouseEvent) {
    e.preventDefault();
    e.stopPropagation();
    onPin(conversation.id, !conversation.is_pinned);
  }

  const showActions = hovered || conversation.is_pinned;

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
      {showActions && (
        <div className="flex shrink-0 items-center gap-0.5">
          <button
            onClick={handlePin}
            className={`rounded p-0.5 transition-colors ${
              conversation.is_pinned
                ? 'text-[var(--accent)]'
                : 'text-muted hover:text-[var(--accent)]'
            }`}
            aria-label={conversation.is_pinned ? 'Sabitlemeyi kaldır' : 'Sabitle'}
            title={conversation.is_pinned ? 'Sabitlemeyi kaldır' : 'Sabitle'}
          >
            <svg
              xmlns="http://www.w3.org/2000/svg"
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill={conversation.is_pinned ? 'currentColor' : 'none'}
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <line x1="12" y1="17" x2="12" y2="22" />
              <path d="M5 17h14v-1.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V6h1a2 2 0 0 0 0-4H8a2 2 0 0 0 0 4h1v4.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24Z" />
            </svg>
          </button>
          {hovered && (
            <button
              onClick={handleDelete}
              className="rounded p-0.5 text-muted hover:text-red-500 transition-colors"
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
        </div>
      )}
    </Link>
  );
}
