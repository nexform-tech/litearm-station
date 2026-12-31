import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { AlertTriangle } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { useStation } from '@/lib/useStation'
import { stationClient } from '@/lib/stationClient'
import type { CurrentDeviceStatus } from '@/lib/types'
import { ControlBar } from './ControlBar'
import { AssistantModule } from '@/features/assistant/AssistantModule'

export function ControlPage() {
  const { t } = useTranslation()
  const { connected, snapshot, lastError } = useStation()
  const [deviceCheck, setDeviceCheck] = useState<CurrentDeviceStatus | null>(null)
  const deviceId = snapshot?.platform.device_id ?? ''
  const platformOnline = snapshot?.platform.online ?? false

  useEffect(() => {
    if (!deviceId) {
      setDeviceCheck(null)
      return
    }
    let cancelled = false
    const check = async () => {
      try {
        const res = await stationClient.currentDevice()
        if (!cancelled) setDeviceCheck(res)
      } catch {
        // keep the previous check result
      }
    }
    void check()
    const timer = platformOnline ? setInterval(() => void check(), 10000) : undefined
    return () => {
      cancelled = true
      if (timer) clearInterval(timer)
    }
  }, [deviceId, platformOnline])

  if (!snapshot) {
    return <div className="text-sm text-muted-foreground">{t('common.loading')}</div>
  }

  const { station, platform } = snapshot
  const leaseRemaining = platform.lease_remaining_s ?? 0

  return (
    <div className="space-y-4">
      <AssistantModule cameras={snapshot.cameras} />

      <Card data-testid="console-card">
        <CardHeader>
          <CardTitle>{t('control.title')}</CardTitle>
          <div className="flex flex-wrap items-center justify-end gap-2">
            {!connected && <Badge tone="warn">{t('control.disconnectedHint')}</Badge>}
            {lastError && <Badge tone="danger">{lastError}</Badge>}
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg bg-muted px-3 py-2 text-xs">
            <span className="text-muted-foreground">{t('control.deviceInfo')}:</span>
            <span className="mono font-semibold text-foreground">{platform.name || '-'}</span>
            <span className="mono text-foreground">{platform.serial || '-'}</span>
            <span className="mono text-muted-foreground">{platform.device_id || '-'}</span>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs md:grid-cols-4">
            <div>
              <div className="text-muted-foreground">{t('control.state')}</div>
              <div className="mono mt-0.5 font-semibold">{station.state}</div>
            </div>
            <div>
              <div className="text-muted-foreground">{t('control.driver')}</div>
              <div className="mono mt-0.5 font-semibold">
                {station.driver.mode} / {station.driver.name}
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">{t('control.platform')}</div>
              <div className="mt-0.5 flex items-center gap-1.5">
                <Badge tone={platform.online ? 'ok' : platform.local ? 'info' : 'danger'}>
                  {platform.online ? t('control.online') : platform.local ? t('topbar.localMode') : t('control.offline')}
                </Badge>
                {platform.online && (
                  <span className="mono text-muted-foreground">
                    {t('control.leaseRemaining')}: {leaseRemaining.toFixed(1)}s
                  </span>
                )}
              </div>
            </div>
            <div>
              <div className="text-muted-foreground">{t('control.reason')}</div>
              <div className="mono mt-0.5 truncate" title={station.reason || platform.last_error}>
                {station.reason || platform.last_error || '-'}
              </div>
            </div>
          </div>
          {station.dry_run && (
            <div className="flex items-center gap-2 rounded-lg bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
              <AlertTriangle className="size-4" />
              {t('control.dryRunBadge')}
            </div>
          )}
          {station.driver.fault && (
            <div className="rounded-lg bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
              {t('control.fault')}: {station.driver.fault}
            </div>
          )}
          {platform.online && deviceCheck && !deviceCheck.consistent && (
            <div className="rounded-lg bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
              <div className="flex items-center gap-1.5 font-semibold">
                <AlertTriangle className="size-4" />
                {t('control.consistencyWarning')}
              </div>
              {deviceCheck.warnings.length > 0 && (
                <ul className="mono mt-1 list-disc pl-5">
                  {deviceCheck.warnings.map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
          <ControlBar dryRun={station.dry_run} connected={connected} />
        </CardContent>
      </Card>
    </div>
  )
}
