'use client';

import { useState, KeyboardEvent, useRef, useEffect } from 'react';
import type { UnitGroup } from '@/lib/types';

interface Props {
  onSend: (content: string) => void;
  disabled?: boolean;
  placeholder?: string;
  unitGroups?: UnitGroup[];
  unitFilter?: string | null;
  onUnitFilterChange?: (value: string | null) => void;
}

export function ChatInput({
  onSend,
  disabled = false,
  placeholder = 'Bir soru sorun...',
  unitGroups,
  unitFilter,
  onUnitFilterChange,
}: Props) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!disabled && textareaRef.current) {
      textareaRef.current.focus();
    }
  }, [disabled]);

  function handleSend() {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }

  function handleInput() {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 160) + 'px';
  }

  const hasUnitFilter = unitGroups && unitGroups.length > 0 && onUnitFilterChange;

  return (
    <div className="border-t border-[var(--border)] bg-background px-4 py-3">
      <div className="mx-auto max-w-2xl space-y-2">
        {hasUnitFilter && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-[var(--muted)] shrink-0">Birim:</span>
            <select
              value={unitFilter ?? ''}
              onChange={(e) => onUnitFilterChange(e.target.value || null)}
              className="flex-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-xs text-foreground outline-none focus:border-[var(--accent)] transition-colors"
            >
              <option value="">Tüm Birimler</option>
              {unitGroups.map((group) => (
                <optgroup key={group.type} label={group.type}>
                  {group.units.map((unit) => (
                    <option key={unit} value={unit}>
                      {unit}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
            {unitFilter && (
              <button
                onClick={() => onUnitFilterChange(null)}
                className="shrink-0 text-xs text-[var(--muted)] hover:text-foreground transition-colors"
                title="Filtreyi temizle"
              >
                ✕
              </button>
            )}
          </div>
        )}

        <div className="flex items-end gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3 py-2 focus-within:border-accent focus-within:ring-1 focus-within:ring-accent transition-colors">
          <textarea
            ref={textareaRef}
            value={value}
            onChange={(e) => {
              setValue(e.target.value);
              handleInput();
            }}
            onKeyDown={handleKeyDown}
            placeholder={placeholder}
            disabled={disabled}
            rows={1}
            className="flex-1 resize-none bg-transparent text-sm text-foreground placeholder:text-muted outline-none disabled:opacity-50"
            style={{ minHeight: '24px', maxHeight: '160px' }}
          />
          <button
            onClick={handleSend}
            disabled={disabled || !value.trim()}
            className="shrink-0 rounded-lg p-1.5 text-muted transition-colors hover:text-foreground disabled:opacity-30 disabled:cursor-not-allowed"
            aria-label="Gönder"
          >
            <svg
              xmlns="http://www.w3.org/2000/svg"
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <line x1="22" y1="2" x2="11" y2="13" />
              <polygon points="22 2 15 22 11 13 2 9 22 2" />
            </svg>
          </button>
        </div>
        <p className="text-center text-xs text-muted">
          Enter ile gönder · Shift+Enter ile yeni satır
        </p>
      </div>
    </div>
  );
}
