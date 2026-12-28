import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui/badge'
import { useStation } from '@/lib/useStation'

const STATE_TONE: Record<string, 'neutral' | 'ok' | 'warn' | 'danger' | 'info'> = {
  idle: 'neutral',
  running: 'ok',
  stopping: 'warn',
  safe_stop: 'warn',
  error: 'danger',
}

export function TopBar() {
  const { t } = useTranslation()
  const { connected, snapshot } = useStation()
  const station = snapshot?.station
  const platform = snapshot?.platform
  const state = station?.state ?? 'idle'
  const identityParts = [platform?.name, platform?.serial, platform?.device_id].filter(Boolean) as string[]
  const deviceName = snapshot ? (identityParts.length > 0 ? identityParts.join(' · ') : t('topbar.noDevice')) : ''

  return (
    <header className="flex h-12 flex-none items-center gap-3 border-b border-border bg-background px-4">
      <div className="flex items-center gap-2">
        <span
          className={`inline-block size-2.5 rounded-full ${connected ? 'bg-[var(--ok)]' : 'bg-[var(--danger)]'}`}
          aria-hidden="true"
        />
        <span className="text-xs text-muted-foreground">{connected ? t('topbar.connected') : t('topbar.disconnected')}</span>
      </div>
      <Badge tone={STATE_TONE[state] ?? 'neutral'}>{state}</Badge>
      {station?.dry_run && <Badge tone="warn">{t('topbar.dryRun')}</Badge>}
      {platform?.local && <Badge tone="info">{t('topbar.localMode')}</Badge>}
      <div className="flex-1" />
      {deviceName && (
        <div className="min-w-0 truncate text-right text-xs" title={deviceName}>
          <span className="text-muted-foreground">{t('topbar.device')}: </span>
          <span className="mono font-medium text-foreground">{deviceName}</span>
        </div>
      )}
    </header>
  )
}
