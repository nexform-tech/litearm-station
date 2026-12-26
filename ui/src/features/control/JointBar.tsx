import { useTranslation } from 'react-i18next'

interface Props {
  index: number
  q: number
  dq: number
  target: number
  low: number
  high: number
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0
  return Math.min(1, Math.max(0, value))
}

export function JointBar({ index, q, dq, target, low, high }: Props) {
  const { t } = useTranslation()
  const span = high - low
  const ratio = (value: number) => (span > 0 ? clamp01((value - low) / span) : 0)
  const qPct = ratio(q)
  const targetPct = ratio(target)
  const width = Math.max(span, 1e-6)

  return (
    <div className="grid grid-cols-[2.5rem_1fr_5.5rem_5.5rem_5.5rem] items-center gap-3 text-xs" data-testid={`joint-${index + 1}`}>
      <span className="mono font-semibold text-foreground">
        {t('control.joint')}
        {index + 1}
      </span>
      <div className="relative h-5 rounded-md bg-muted" title={`${low.toFixed(3)} .. ${high.toFixed(3)} rad`}>
        <div
          className="absolute top-0 bottom-0 rounded-md bg-[var(--accent-soft)]"
          style={{ left: '0%', width: '100%' }}
        />
        <div
          className="absolute top-1/2 h-3 w-1 -translate-y-1/2 rounded bg-[var(--warn)]"
          style={{ left: `calc(${targetPct * 100}% - 2px)` }}
          title={`${t('control.target')} ${target.toFixed(3)}`}
        />
        <div
          className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-[var(--accent)] shadow"
          style={{ left: `${qPct * 100}%` }}
        />
        <div
          className="absolute bottom-0 left-0 h-0.5 bg-[var(--accent)]/50"
          style={{ width: `${clamp01((q - low) / width) * 100}%` }}
        />
      </div>
      <span className="mono text-right text-foreground">{q.toFixed(3)}</span>
      <span className="mono text-right text-muted-foreground">{dq.toFixed(3)}</span>
      <span className="mono text-right text-muted-foreground">{target.toFixed(3)}</span>
    </div>
  )
}
