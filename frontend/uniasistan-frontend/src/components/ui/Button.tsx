import { ButtonHTMLAttributes } from 'react';
import { Spinner } from './Spinner';

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'ghost' | 'danger';
  loading?: boolean;
}

const variants = {
  primary:
    'bg-accent text-white hover:bg-[var(--accent-hover)] disabled:opacity-50',
  ghost:
    'bg-transparent text-foreground hover:bg-[var(--surface)] disabled:opacity-50',
  danger:
    'bg-transparent text-red-500 hover:bg-red-500/10 disabled:opacity-50',
};

export function Button({
  variant = 'primary',
  loading = false,
  children,
  className = '',
  disabled,
  ...props
}: ButtonProps) {
  return (
    <button
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors cursor-pointer ${variants[variant]} ${className}`}
      disabled={disabled || loading}
      {...props}
    >
      {loading && <Spinner size="sm" />}
      {children}
    </button>
  );
}
