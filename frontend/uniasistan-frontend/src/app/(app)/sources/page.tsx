'use client';

import { useEffect, useRef, useState } from 'react';
import { getSourcesCatalogApi, listSourcesApi } from '@/lib/api';
import type { SourceDoc } from '@/lib/api';

const PAGE_SIZE_OPTIONS = [10, 20, 50];

export default function SourcesPage() {
  const [catalog, setCatalog] = useState<Record<string, string[]>>({});
  const [catalogLoading, setCatalogLoading] = useState(true);

  const [unitType, setUnitType] = useState('');
  const [unitName, setUnitName] = useState('');
  const [search, setSearch] = useState('');
  const [searchInput, setSearchInput] = useState('');

  const [pageSize, setPageSize] = useState(20);
  const [page, setPage] = useState(0); // 0-indexed

  const [docs, setDocs] = useState<SourceDoc[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);

  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    getSourcesCatalogApi()
      .then(setCatalog)
      .finally(() => setCatalogLoading(false));
  }, []);

  useEffect(() => {
    setLoading(true);
    listSourcesApi({
      unitType: unitType || undefined,
      unitName: unitName || undefined,
      search: search || undefined,
      skip: page * pageSize,
      limit: pageSize,
    })
      .then((res) => {
        setDocs(res.items);
        setTotal(res.total);
      })
      .catch(() => { setDocs([]); setTotal(0); })
      .finally(() => setLoading(false));
  }, [unitType, unitName, search, page, pageSize]);

  const unitTypes = Object.keys(catalog).sort();
  const unitNames = unitType ? (catalog[unitType] ?? []).sort() : [];
  const totalPages = Math.ceil(total / pageSize);

  function handleUnitTypeChange(val: string) {
    setUnitType(val);
    setUnitName('');
    setPage(0);
  }

  function handleUnitNameChange(val: string) {
    setUnitName(val);
    setPage(0);
  }

  function handleSearchChange(val: string) {
    setSearchInput(val);
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      setSearch(val);
      setPage(0);
    }, 350);
  }

  function handlePageSizeChange(val: number) {
    setPageSize(val);
    setPage(0);
  }

  function clearFilters() {
    setUnitType('');
    setUnitName('');
    setSearch('');
    setSearchInput('');
    setPage(0);
  }

  const hasFilters = unitType || unitName || search;

  return (
    <div className="flex h-full flex-col overflow-hidden">
      {/* Header */}
      <div className="border-b border-[var(--border)] px-6 py-4">
        <h1 className="text-base font-semibold">Kaynaklar</h1>
        <p className="mt-0.5 text-xs text-muted">
          ADÜ resmî belgelerinden derlenen kaynak listesi. Belge adları üniversite sitesinden alındığı için içeriği tam yansıtmayabilir.
        </p>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-2 border-b border-[var(--border)] px-6 py-3">
        {/* Search */}
        <div className="relative">
          <span className="pointer-events-none absolute inset-y-0 left-2.5 flex items-center text-muted">
            <svg xmlns="http://www.w3.org/2000/svg" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </span>
          <input
            type="text"
            placeholder="Belge adı ara..."
            value={searchInput}
            onChange={(e) => handleSearchChange(e.target.value)}
            className="rounded-lg border border-[var(--border)] bg-[var(--surface)] py-1.5 pl-7 pr-3 text-sm focus:outline-none focus:ring-2 focus:ring-[var(--primary)]"
          />
        </div>

        {/* Unit type */}
        <select
          value={unitType}
          onChange={(e) => handleUnitTypeChange(e.target.value)}
          disabled={catalogLoading}
          className="rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-[var(--primary)] disabled:opacity-50"
        >
          <option value="">Tüm birim türleri</option>
          {unitTypes.map((t) => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>

        {/* Unit name */}
        <select
          value={unitName}
          onChange={(e) => handleUnitNameChange(e.target.value)}
          disabled={!unitType || catalogLoading}
          className="rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-[var(--primary)] disabled:opacity-50"
        >
          <option value="">Tüm birimler</option>
          {unitNames.map((n) => (
            <option key={n} value={n}>{n}</option>
          ))}
        </select>

        {hasFilters && (
          <button
            onClick={clearFilters}
            className="rounded-lg px-3 py-1.5 text-xs text-muted hover:bg-[var(--border)] transition-colors"
          >
            Temizle
          </button>
        )}
      </div>

      {/* Document list */}
      <div className="flex-1 overflow-y-auto px-6 py-4">
        {loading ? (
          <p className="text-sm text-muted">Yükleniyor...</p>
        ) : docs.length === 0 ? (
          <p className="text-sm text-muted">Belge bulunamadı.</p>
        ) : (
          <div className="space-y-1">
            {docs.map((doc, i) => (
              <div
                key={i}
                className="flex items-start gap-3 rounded-lg px-3 py-2.5 hover:bg-[var(--border)] transition-colors"
              >
                <span className="mt-0.5 shrink-0 text-muted">
                  <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                    <polyline points="14 2 14 8 20 8" />
                  </svg>
                </span>
                <div className="min-w-0 flex-1">
                  <a
                    href={doc.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-sm font-medium hover:underline"
                  >
                    {doc.link_text || doc.unit_name}
                  </a>
                  <p className="text-xs text-muted">{doc.unit_name} · {doc.unit_type}</p>
                </div>
                <span className="shrink-0 rounded px-1.5 py-0.5 text-xs uppercase text-muted ring-1 ring-[var(--border)]">
                  {doc.file_type}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Footer: pagination */}
      {!loading && total > 0 && (
        <div className="flex items-center justify-between border-t border-[var(--border)] px-6 py-3">
          <div className="flex items-center gap-2 text-xs text-muted">
            <span>Sayfa başına:</span>
            {PAGE_SIZE_OPTIONS.map((n) => (
              <button
                key={n}
                onClick={() => handlePageSizeChange(n)}
                className={`rounded px-2 py-0.5 transition-colors ${
                  pageSize === n
                    ? 'bg-[var(--primary)] text-white'
                    : 'hover:bg-[var(--border)]'
                }`}
              >
                {n}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-3 text-xs text-muted">
            <span>
              {page * pageSize + 1}–{Math.min((page + 1) * pageSize, total)} / {total} belge
            </span>
            <div className="flex gap-1">
              <button
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                disabled={page === 0}
                className="rounded p-1 hover:bg-[var(--border)] disabled:opacity-30 transition-colors"
                aria-label="Önceki sayfa"
              >
                <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <polyline points="15 18 9 12 15 6" />
                </svg>
              </button>
              <span className="px-1">{page + 1} / {totalPages}</span>
              <button
                onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                disabled={page >= totalPages - 1}
                className="rounded p-1 hover:bg-[var(--border)] disabled:opacity-30 transition-colors"
                aria-label="Sonraki sayfa"
              >
                <svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <polyline points="9 18 15 12 9 6" />
                </svg>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
