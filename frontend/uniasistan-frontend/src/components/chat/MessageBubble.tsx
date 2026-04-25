'use client';

import { useState } from 'react';
import type { MessageRead } from '@/lib/types';

interface SourceItem {
  unit_name: string;
  link_text: string;
  document_context: string;
  source_url: string;
}

interface FoodMenuEntry {
  date: string;
  day_name: string;
  items: string[];
}

interface FoodMenu {
  type: 'daily' | 'weekly';
  entries: FoodMenuEntry[];
}

interface Props {
  message: MessageRead;
  isStreaming?: boolean;
  onRegenerate?: () => void;
}

function formatMenuDate(iso: string): string {
  const [y, m, d] = iso.split('-');
  return `${d}.${m}.${y}`;
}

function FoodMenuCard({ foodMenu }: { foodMenu: FoodMenu }) {
  return (
    <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
      <div className="px-3 py-2 border-b border-[var(--border)] flex items-center gap-2">
        <span className="text-base">🍽️</span>
        <p className="text-xs font-semibold text-[var(--foreground)]">
          {foodMenu.type === 'weekly' ? 'Haftalık Yemek Menüsü' : 'Yemek Menüsü'}
        </p>
      </div>
      <div className={foodMenu.type === 'weekly' ? 'divide-y divide-[var(--border)]' : ''}>
        {foodMenu.entries.map((entry, i) => (
          <div key={i} className="px-3 py-2.5">
            {foodMenu.type === 'weekly' && (
              <p className="text-xs font-semibold text-[var(--accent)] mb-1.5">
                {entry.day_name}
                <span className="text-[var(--muted)] font-normal ml-1.5">
                  {formatMenuDate(entry.date)}
                </span>
              </p>
            )}
            {foodMenu.type === 'daily' && (
              <p className="text-xs text-[var(--muted)] mb-1.5">
                {entry.day_name} · {formatMenuDate(entry.date)}
              </p>
            )}
            <ul className="space-y-0.5">
              {entry.items.map((item, j) => (
                <li key={j} className="flex items-start gap-1.5 text-xs text-[var(--foreground)]">
                  <span className="text-[var(--muted)] mt-px select-none shrink-0">·</span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}

function buildPlainText(content: string, foodMenu: FoodMenu | null): string {
  if (!foodMenu) return content;
  const lines: string[] = [content];
  for (const entry of foodMenu.entries) {
    if (foodMenu.type === 'weekly') {
      lines.push(`\n${entry.day_name} (${formatMenuDate(entry.date)}):`);
    }
    entry.items.forEach((item) => lines.push(`- ${item}`));
  }
  return lines.join('\n');
}

function buildSourcedText(plainText: string, sourceItems: SourceItem[]): string {
  const withUrl = sourceItems.filter((s) => s.source_url);
  if (withUrl.length === 0) return plainText;
  const lines = withUrl.map((s, i) => {
    const label = s.link_text || s.document_context || s.unit_name || `Kaynak ${i + 1}`;
    return `${i + 1}- ${label} --> ${s.source_url}`;
  });
  return `${plainText}\n\nKaynaklar:\n${lines.join('\n')}`;
}

function CopyButton({
  label,
  onCopy,
}: {
  label: string;
  onCopy: () => string;
}) {
  const [copied, setCopied] = useState(false);

  async function handleClick() {
    try {
      await navigator.clipboard.writeText(onCopy());
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // clipboard not available
    }
  }

  return (
    <button
      onClick={handleClick}
      className="flex items-center gap-1 text-xs text-[var(--muted)] hover:text-[var(--foreground)] transition-colors"
    >
      {copied ? (
        <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
          <polyline points="20 6 9 17 4 12" />
        </svg>
      ) : (
        <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
        </svg>
      )}
      <span>{copied ? 'Kopyalandı!' : label}</span>
    </button>
  );
}

export function MessageBubble({ message, isStreaming = false, onRegenerate }: Props) {
  const isUser = message.role === 'user';
  const [hovered, setHovered] = useState(false);

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] rounded-2xl rounded-tr-sm bg-foreground px-4 py-2.5 text-sm leading-relaxed text-background">
          {message.content}
        </div>
      </div>
    );
  }

  const sources = message.sources as { items?: SourceItem[]; food_menu?: FoodMenu } | null;
  const foodMenu = sources?.food_menu ?? null;
  const sourceItems = sources?.items?.filter(
    (item) => item.link_text || item.document_context || item.unit_name
  ) ?? [];

  const hasSources = sourceItems.some((s) => s.source_url);

  return (
    <div
      className="flex justify-start"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div className="max-w-[80%] space-y-2">
        {/* Text content */}
        {!(foodMenu && !isStreaming) && (
          <div className="text-sm leading-relaxed text-foreground whitespace-pre-wrap">
            {isStreaming && !message.content ? (
              <span className="text-[var(--muted)] animate-pulse">Kaynaklar aranıyor...</span>
            ) : (
              <>
                {message.content || null}
                {isStreaming && (
                  <span className="inline-block w-0.5 h-4 bg-foreground ml-0.5 align-middle animate-pulse" />
                )}
              </>
            )}
          </div>
        )}

        {isStreaming && foodMenu && (
          <div className="text-sm leading-relaxed text-foreground whitespace-pre-wrap">
            {message.content || null}
            <span className="inline-block w-0.5 h-4 bg-foreground ml-0.5 align-middle animate-pulse" />
          </div>
        )}

        {!isStreaming && foodMenu && <FoodMenuCard foodMenu={foodMenu} />}

        {!isStreaming && sourceItems.length > 0 && (
          <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-2.5">
            <p className="text-xs font-semibold text-[var(--muted)] mb-2">Kaynaklar</p>
            <ul className="space-y-1.5">
              {sourceItems.map((item, i) => {
                const label = item.link_text || item.document_context || item.unit_name;
                return (
                  <li key={i} className="flex items-start gap-1.5 text-xs">
                    <span className="text-[var(--muted)] mt-px select-none">·</span>
                    <span>
                      {item.source_url ? (
                        <a
                          href={item.source_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-[var(--accent)] hover:underline underline-offset-2"
                        >
                          {label}
                        </a>
                      ) : (
                        <span className="text-[var(--foreground)]">{label}</span>
                      )}
                      {item.unit_name && item.unit_name !== label && (
                        <span className="text-[var(--muted)] ml-1">— {item.unit_name}</span>
                      )}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        )}

        {/* Copy + Regenerate actions */}
        {!isStreaming && hovered && message.content && (
          <div className="flex items-center gap-3 pt-0.5">
            <CopyButton
              label="Kopyala"
              onCopy={() => buildPlainText(message.content, foodMenu)}
            />
            {hasSources && (
              <CopyButton
                label="Kaynaklı kopyala"
                onCopy={() =>
                  buildSourcedText(buildPlainText(message.content, foodMenu), sourceItems)
                }
              />
            )}
            {onRegenerate && (
              <button
                onClick={onRegenerate}
                className="flex items-center gap-1 text-xs text-[var(--muted)] hover:text-[var(--foreground)] transition-colors"
                title="Yeniden oluştur"
              >
                <svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
                  <path d="M3 3v5h5" />
                </svg>
                <span>Yeniden oluştur</span>
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
