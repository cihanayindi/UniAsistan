import type { MessageRead } from '@/lib/types';

interface SourceItem {
  unit_name: string;
  link_text: string;
  document_context: string;
  source_url: string;
}

interface Props {
  message: MessageRead;
  isStreaming?: boolean;
}

export function MessageBubble({ message, isStreaming = false }: Props) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[75%] rounded-2xl rounded-tr-sm bg-foreground px-4 py-2.5 text-sm leading-relaxed text-background">
          {message.content}
        </div>
      </div>
    );
  }

  const sources = message.sources as { items?: SourceItem[] } | null;
  const sourceItems = sources?.items?.filter(
    (item) => item.link_text || item.document_context || item.unit_name
  ) ?? [];

  return (
    <div className="flex justify-start">
      <div className="max-w-[80%] space-y-2">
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
      </div>
    </div>
  );
}
