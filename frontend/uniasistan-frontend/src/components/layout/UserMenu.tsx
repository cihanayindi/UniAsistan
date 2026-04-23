'use client';

import { useAuth } from '@/context/AuthContext';

export function UserMenu() {
  const { user, logout } = useAuth();

  return (
    <div className="flex items-center justify-between gap-2">
      <div className="min-w-0">
        <p className="truncate text-sm font-medium">{user?.full_name}</p>
        <p className="truncate text-xs text-muted">{user?.email}</p>
      </div>
      <button
        onClick={logout}
        className="shrink-0 rounded-lg p-1.5 text-muted hover:bg-[var(--border)] transition-colors"
        title="Çıkış Yap"
        aria-label="Çıkış Yap"
      >
        <svg
          xmlns="http://www.w3.org/2000/svg"
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
          <polyline points="16 17 21 12 16 7" />
          <line x1="21" y1="12" x2="9" y2="12" />
        </svg>
      </button>
    </div>
  );
}
