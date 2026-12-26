import * as React from 'react'
import { cn } from '@/lib/utils'

type Tone = 'neutral' | 'ok' | 'warn' | 'danger' | 'info'

const toneClass: Record<Tone, string> = {
  neutral: 'bg-muted text-muted-foreground border-border',
  ok: 'bg-[var(--ok-soft)] text-[var(--ok)] border-transparent',
  warn: 'bg-[var(--warn-soft)] text-[var(--warn)] border-transparent',
  danger: 'bg-[var(--danger-soft)] text-[var(--danger)] border-transparent',
  info: 'bg-[var(--accent-soft)] text-[var(--accent)] border-transparent',
}

export function Badge({ tone = 'neutral', className, ...props }: React.HTMLAttributes<HTMLSpanElement> & { tone?: Tone }) {
  return (
    <span
      className={cn('inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium', toneClass[tone], className)}
      {...props}
    />
  )
}
