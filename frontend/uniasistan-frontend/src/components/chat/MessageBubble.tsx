'use client';

import { useState } from 'react';
import type { MessageRead } from '@/lib/types';
import { submitFeedbackApi } from '@/lib/api';

interface SourceItem {
  unit_name: string;
  link_text: string;
  document_context: string;
  source_url: string;
}

interface GroundingItem {
  sentence: string;
  source_url: string;
  preview: string;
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

type FeedbackRating = 'thumbs_up' | 'thumbs_down' | null;

const FEEDBACK_REASONS: { value: string; label: string }[] = [
  { value: 'too_short', label: 'Cevap çok kısaydı' },
  { value: 'irrelevant', label: 'Soruyla alakasızdı' },
  { value: 'incorrect_or_incomplete', label: 'Bilgi hatalı veya eksikti' },
  { value: 'hard_to_understand', label: 'Anlaşılması zordu' },
];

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

function CopyButton({ label, onCopy }: { label: string; onCopy: () => string }) {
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
  const [feedback, setFeedback] = useState<FeedbackRating>(null);
  const [showReasonPanel, setShowReasonPanel] = useState(false);
  const [selectedReason, setSelectedReason] = useState<string | null>(null);
  const [feedbackLoading, setFeedbackLoading] = useState(false);
  const [isGroundingOpen, setIsGroundingOpen] = useState(false);

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] rounded-2xl rounded-tr-sm bg-foreground px-4 py-2.5 text-sm leading-relaxed text-background">
          {message.content}
        </div>
      </div>
    );
  }

  const sources = message.sources as { items?: SourceItem[]; food_menu?: FoodMenu; grounding?: GroundingItem[] } | null;
  const foodMenu = sources?.food_menu ?? null;
  const sourceItems = sources?.items?.filter(
    (item) => item.link_text || item.document_context || item.unit_name
  ) ?? [];
  const hasSources = sourceItems.some((s) => s.source_url);
  const groundingItems = sources?.grounding ?? [];
  const uniqueGroundingUrls = new Set(groundingItems.map((g) => g.source_url).filter(Boolean)).size;

  async function handleThumbsUp() {
    if (feedbackLoading) return;
    setFeedbackLoading(true);
    try {
      const result = await submitFeedbackApi(message.conversation_id, message.id, 'thumbs_up');
      setFeedback((result.rating as FeedbackRating) ?? null);
      setShowReasonPanel(false);
      setSelectedReason(null);
    } catch {
      // ignore
    } finally {
      setFeedbackLoading(false);
    }
  }

  async function handleThumbsDown() {
    if (feedbackLoading) return;
    if (feedback === 'thumbs_down') {
      // Toggle off
      setFeedbackLoading(true);
      try {
        const result = await submitFeedbackApi(message.conversation_id, message.id, 'thumbs_down');
        setFeedback((result.rating as FeedbackRating) ?? null);
        setShowReasonPanel(false);
        setSelectedReason(null);
      } catch {
        // ignore
      } finally {
        setFeedbackLoading(false);
      }
      return;
    }
    setShowReasonPanel(true);
    setSelectedReason(null);
  }

  async function handleReasonSubmit() {
    if (feedbackLoading) return;
    setFeedbackLoading(true);
    try {
      const result = await submitFeedbackApi(
        message.conversation_id,
        message.id,
        'thumbs_down',
        selectedReason ?? undefined,
      );
      setFeedback((result.rating as FeedbackRating) ?? null);
      setShowReasonPanel(false);
    } catch {
      // ignore
    } finally {
      setFeedbackLoading(false);
    }
  }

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

        {/* Grounding toggle + panel */}
        {!isStreaming && groundingItems.length > 0 && (
          <div>
            <button
              onClick={() => setIsGroundingOpen((v) => !v)}
              className="flex items-center gap-1.5 text-xs text-[var(--muted)] hover:text-[var(--foreground)] transition-colors"
            >
              <svg xmlns="http://www.w3.org/2000/svg" width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="11" cy="11" r="8" />
                <line x1="21" y1="21" x2="16.65" y2="16.65" />
              </svg>
              <span>
                {uniqueGroundingUrls > 0
                  ? `Bu cevap ${uniqueGroundingUrls} kaynaktan oluşturuldu`
                  : 'Kaynak eşleştirmesi'}
              </span>
              <span className="text-[var(--muted)]/60">•</span>
              <span>{isGroundingOpen ? 'Gizle' : 'Detayı göster'}</span>
              <svg
                xmlns="http://www.w3.org/2000/svg"
                width="10"
                height="10"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className={`transition-transform ${isGroundingOpen ? 'rotate-180' : ''}`}
              >
                <polyline points="6 9 12 15 18 9" />
              </svg>
            </button>

            {isGroundingOpen && (
              <div className="mt-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] divide-y divide-[var(--border)]">
                {groundingItems.map((item, i) => {
                  const matched = sourceItems.find((s) => s.source_url === item.source_url);
                  const sourceLabel =
                    matched?.link_text || matched?.document_context || matched?.unit_name || null;
                  return (
                    <div key={i} className="px-3 py-2 space-y-1">
                      <p className="text-xs text-[var(--foreground)] leading-relaxed">
                        &ldquo;{item.sentence}&rdquo;
                      </p>
                      <p className="text-xs text-[var(--muted)] leading-relaxed line-clamp-2">
                        {item.preview}
                      </p>
                      {sourceLabel && (
                        <p className="text-xs text-[var(--muted)]/70">{sourceLabel}</p>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Action row: copy + regenerate + feedback */}
        {!isStreaming && (hovered || feedback !== null || showReasonPanel) && message.content && (
          <div className="space-y-2 pt-0.5">
            <div className="flex items-center gap-3">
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

              {/* Feedback buttons */}
              <div className="flex items-center gap-1 ml-auto">
                <button
                  onClick={handleThumbsUp}
                  disabled={feedbackLoading}
                  title="Faydalı"
                  className={`rounded p-0.5 transition-colors ${
                    feedback === 'thumbs_up'
                      ? 'text-green-500'
                      : 'text-[var(--muted)] hover:text-green-500'
                  } disabled:opacity-50`}
                >
                  <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill={feedback === 'thumbs_up' ? 'currentColor' : 'none'} stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3H14z" />
                    <path d="M7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3" />
                  </svg>
                </button>
                <button
                  onClick={handleThumbsDown}
                  disabled={feedbackLoading}
                  title="Faydalı değil"
                  className={`rounded p-0.5 transition-colors ${
                    feedback === 'thumbs_down'
                      ? 'text-red-500'
                      : 'text-[var(--muted)] hover:text-red-500'
                  } disabled:opacity-50`}
                >
                  <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill={feedback === 'thumbs_down' ? 'currentColor' : 'none'} stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3H10z" />
                    <path d="M17 2h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17" />
                  </svg>
                </button>
              </div>
            </div>

            {/* Reason panel (thumbs down) */}
            {showReasonPanel && (
              <div className="flex flex-wrap items-center gap-1.5">
                {FEEDBACK_REASONS.map((r) => (
                  <button
                    key={r.value}
                    onClick={() => setSelectedReason(selectedReason === r.value ? null : r.value)}
                    className={`rounded-full border px-2.5 py-0.5 text-xs transition-colors ${
                      selectedReason === r.value
                        ? 'border-[var(--accent)] bg-[var(--accent)]/10 text-[var(--accent)]'
                        : 'border-[var(--border)] text-[var(--muted)] hover:border-[var(--accent)] hover:text-[var(--foreground)]'
                    }`}
                  >
                    {r.label}
                  </button>
                ))}
                <button
                  onClick={handleReasonSubmit}
                  disabled={feedbackLoading}
                  className="ml-1 rounded-full bg-[var(--foreground)] px-2.5 py-0.5 text-xs text-[var(--background)] transition-opacity disabled:opacity-50"
                >
                  {feedbackLoading ? '...' : 'Gönder'}
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
