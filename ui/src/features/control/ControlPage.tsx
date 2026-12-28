import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { AlertTriangle } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { useStation, useLogs } from '@/lib/useStation'
import { stationClient } from '@/lib/stationClient'
import { formatTime } from '@/lib/utils'
import type { CurrentDeviceStatus } from '@/lib/types'
import { JointBar } from './JointBar'
import { ControlBar } from './ControlBar'
import { MetricsPanel, type RttPoint } from './MetricsPanel'
import { CameraCard } from '@/features/camera/CameraCard'

export function ControlPage() {
  const { t } = useTranslation()
  const { connected, snapshot, lastError } = useStation()
  const logs = useLogs()
  const [history, setHistory] = useState<RttPoint[]>([])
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

  useEffect(() => {
    if (!snapshot) return
    setHistory((prev) => {
      const last = prev[prev.length - 1]
      if (last && Math.abs(last.t - snapshot.ts) < 1e-6) return prev
      const next = [
        ...prev,
        { t: snapshot.ts, policy: snapshot.policy.rtt_p95_ms, heartbeat: snapshot.platform.heartbeat_rtt_ms.p95 },
      ]
      return next.slice(-60)
    })
  }, [snapshot])

  const recentLogs = useMemo(() => logs.slice(-8).toReversed(), [logs])

  if (!snapshot) {
    return <div className="text-sm text-muted-foreground">{t('common.loading')}</div>
  }

  const { station, platform, policy } = snapshot
  const leaseRemaining = platform.lease_remaining_s ?? 0

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-lg font-semibold">{t('control.title')}</h1>
        {!connected && <Badge tone="warn">{t('control.disconnectedHint')}</Badge>}
        {lastError && <Badge tone="danger">{lastError}</Badge>}
      </div>

      <Card>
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

      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>{t('control.joints')}</CardTitle>
            <div className="mono flex gap-3 text-[0.65rem] text-muted-foreground">
              <span>{t('control.position')}</span>
              <span>{t('control.velocity')}</span>
              <span>{t('control.target')}</span>
            </div>
          </CardHeader>
          <CardContent className="space-y-2.5">
            {station.q.map((q, i) => (
              <JointBar
                key={i}
                index={i}
                q={q}
                dq={station.dq[i] ?? 0}
                target={station.target[i] ?? 0}
                low={station.limits.low[i] ?? -1}
                high={station.limits.high[i] ?? 1}
              />
            ))}
          </CardContent>
        </Card>

        <div className="space-y-4">
          <CameraCard cameras={snapshot.cameras} />
          <Card>
            <CardHeader>
              <CardTitle>{t('control.recentLogs')}</CardTitle>
              <Link to="/logs" className="text-xs text-[var(--accent)] hover:underline">
                {t('control.viewAllLogs')}
              </Link>
            </CardHeader>
            <CardContent className="space-y-1 text-xs">
              {recentLogs.length === 0 && <div className="text-muted-foreground">{t('logs.noLogs')}</div>}
              {recentLogs.map((entry) => (
                <div key={entry.seq} className="flex gap-2">
                  <span className="mono flex-none text-muted-foreground">{formatTime(entry.ts)}</span>
                  <span className="flex-none font-semibold uppercase text-muted-foreground">{entry.level}</span>
                  <span className="truncate">{entry.message}</span>
                </div>
              ))}
            </CardContent>
          </Card>
        </div>
      </div>

      <MetricsPanel snapshot={snapshot} history={history} />
      <div className="text-[0.65rem] text-muted-foreground">
        {t('control.checkpoint')}: {policy.checkpoint}
      </div>
    </div>
  )
}
