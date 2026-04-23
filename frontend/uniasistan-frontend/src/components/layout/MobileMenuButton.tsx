interface Props {
  onClick: () => void;
}

export function MobileMenuButton({ onClick }: Props) {
  return (
    <button
      onClick={onClick}
      className="rounded-lg p-2 text-muted hover:bg-[var(--surface)] transition-colors"
      aria-label="Menüyü aç"
    >
      <svg
        xmlns="http://www.w3.org/2000/svg"
        width="20"
        height="20"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <line x1="3" y1="12" x2="21" y2="12" />
        <line x1="3" y1="6" x2="21" y2="6" />
        <line x1="3" y1="18" x2="21" y2="18" />
      </svg>
    </button>
  );
}
