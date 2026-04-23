'use client';

import { useState, FormEvent } from 'react';
import Link from 'next/link';
import { useAuth } from '@/context/AuthContext';
import { Input } from '@/components/ui/Input';
import { Button } from '@/components/ui/Button';

export default function LoginPage() {
  const { login } = useAuth();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      await login(email, password);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Giriş başarısız.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <h1 className="mb-1 text-xl font-semibold">Giriş Yap</h1>
      <p className="mb-6 text-sm text-muted">UniAsistan&apos;a hoş geldiniz</p>

      <form onSubmit={handleSubmit} className="flex flex-col gap-4">
        <Input
          label="E-posta"
          type="email"
          placeholder="ornek@uni.edu.tr"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          required
          autoComplete="email"
        />
        <Input
          label="Şifre"
          type="password"
          placeholder="••••••••"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
          autoComplete="current-password"
        />

        {error && (
          <p className="rounded-lg bg-red-500/10 px-3 py-2 text-sm text-red-500">
            {error}
          </p>
        )}

        <Button type="submit" loading={loading} className="w-full mt-1">
          Giriş Yap
        </Button>
      </form>

      <p className="mt-5 text-center text-sm text-muted">
        Hesabın yok mu?{' '}
        <Link href="/register" className="text-accent hover:underline">
          Kayıt Ol
        </Link>
      </p>
    </div>
  );
}
