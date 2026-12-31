import { useCallback, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Table, Td, Th } from '@/components/ui/table'
import { stationClient } from '@/lib/stationClient'
import type {
  PostprocessCalibrationResult,
  PostprocessInfo,
  StationConfigResponse,
} from '@/lib/types'

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

function parseNumbers(text: string): number[] {
  return text
    .split(/[\s,]+/)
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => Number(part))
}

function fmtNumbers(values?: number[] | null): string {
  return (values ?? []).map((v) => String(Number(v.toFixed(6)))).join(', ')
}

function sourceLabel(source?: string): string {
  if (source === 'model_default') return 'model'
  if (source === 'station.yaml') return 'station.yaml'
  if (source === 'device_calibration') return 'device calibration'
  return source ?? '-'
}

export function SettingsPage() {
  const { t } = useTranslation()
  const [response, setResponse] = useState<StationConfigResponse | null>(null)
  const [error, setError] = useState('')
  const [postprocess, setPostprocess] = useState<PostprocessInfo | null>(null)
  const [readyText, setReadyText] = useState('')
  const [spanText, setSpanText] = useState('')
  const [offsetText, setOffsetText] = useState('')
  const [emaText, setEmaText] = useState('')
  const [maxSpeedText, setMaxSpeedText] = useState('')
  const [preview, setPreview] = useState<PostprocessCalibrationResult | null>(null)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)

  const applyInfo = useCallback((info: PostprocessInfo) => {
    setPostprocess(info)
    const eff = info.effective ?? {}
    setReadyText(fmtNumbers(eff.window?.ready))
    setSpanText(fmtNumbers(eff.window?.span))
    setOffsetText(fmtNumbers(eff.level_offset))
    setEmaText(eff.ema_alpha !== undefined ? String(eff.ema_alpha) : '')
    setMaxSpeedText(eff.max_speed !== undefined ? String(eff.max_speed) : '')
  }, [])

  const load = useCallback(async () => {
    try {
      const res = await stationClient.getConfig()
      setResponse(res)
      setError('')
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  const loadPostprocess = useCallback(async () => {
    try {
      const info = await stationClient.getPolicyPostprocess()
      applyInfo(info)
    } catch (err) {
      setMessage(errorText(err))
    }
  }, [applyInfo])

  useEffect(() => {
    void load()
    void loadPostprocess()
  }, [load, loadPostprocess])

  const save = async () => {
    setBusy(true)
    setMessage('')
    try {
      const ready = parseNumbers(readyText)
      const span = parseNumbers(spanText)
      const offset = parseNumbers(offsetText)
      const body: Record<string, unknown> = {}
      if (ready.length || span.length) body.window = { ready, span }
      if (offset.length) body.level_offset = offset
      if (emaText.trim()) body.ema_alpha = Number(emaText)
      if (maxSpeedText.trim()) body.max_speed = Number(maxSpeedText)
      const info = await stationClient.updatePolicyPostprocess(body)
      applyInfo(info)
      setMessage(t('settings.postprocessSaved'))
    } catch (err) {
      setMessage(`${t('settings.postprocessFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const importDefaults = () => {
    const defaults = (postprocess?.model_defaults ?? null) as Record<string, unknown> | null
    if (!defaults) {
      setMessage(t('settings.postprocessNoModelDefaults'))
      return
    }
    const win = (defaults.window ?? {}) as Record<string, unknown>
    if (Array.isArray(win.ready)) setReadyText(fmtNumbers(win.ready as number[]))
    if (Array.isArray(win.span)) setSpanText(fmtNumbers(win.span as number[]))
    if (defaults.ema_alpha !== undefined) setEmaText(String(defaults.ema_alpha))
    if (defaults.max_speed !== undefined) setMaxSpeedText(String(defaults.max_speed))
    if (Array.isArray(defaults.level_offset)) setOffsetText(fmtNumbers(defaults.level_offset as number[]))
    setMessage(t('settings.postprocessImported'))
  }

  const calibratePreview = async () => {
    setBusy(true)
    setMessage('')
    try {
      const res = await stationClient.calibratePolicyPostprocess({ duration_s: 3, dry_preview: true })
      setPreview(res)
      if (res.ok) {
        setOffsetText(fmtNumbers(res.level_offset))
        setMessage(t('settings.postprocessPreviewReady'))
      } else {
        setMessage(`${t('settings.postprocessFailed')}: ${res.error ?? ''}`)
      }
    } catch (err) {
      setMessage(`${t('settings.postprocessFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const applyCalibration = async () => {
    setBusy(true)
    setMessage('')
    try {
      const res = await stationClient.calibratePolicyPostprocess({ duration_s: 3, apply: true })
      setPreview(res)
      if (res.ok && res.applied) {
        setMessage(t('settings.postprocessCalibrationSaved'))
        await loadPostprocess()
      } else {
        setMessage(`${t('settings.postprocessFailed')}: ${res.error ?? ''}`)
      }
    } catch (err) {
      setMessage(`${t('settings.postprocessFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const resetCalibration = async () => {
    setBusy(true)
    setMessage('')
    try {
      const res = await stationClient.deletePostprocessCalibration()
      applyInfo(res.postprocess)
      setPreview(null)
      setMessage(t('settings.postprocessCalibrationReset'))
    } catch (err) {
      setMessage(`${t('settings.postprocessFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const ready = parseNumbers(readyText)
  const span = parseNumbers(spanText)
  const offsets = parseNumbers(offsetText)
  const sources = postprocess?.sources ?? {}

  return (
    <div className="space-y-4">
      <h1 className="text-lg font-semibold">{t('settings.title')}</h1>

      {error && (
        <div className="rounded-lg bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">{error}</div>
      )}

      {response && (
        <Card>
          <CardHeader>
            <CardTitle>{t('settings.credentials')}</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-1 text-xs md:grid-cols-2">
            <div className="mono">
              {t('settings.configPath')}: {response.paths.config || '-'}
            </div>
            <div className="mono">
              {t('settings.credentialsPath')}: {response.paths.credentials || '-'}
            </div>
            <div className="mono">
              {t('settings.logsPath')}: {response.paths.logs || '-'}
            </div>
            <div className="mono">API Key: {response.credentials.api_key || '-'}</div>
            <div className="mono">API URL: {response.credentials.api_url}</div>
            <div className="mono">Gateway: {response.credentials.gateway_url}</div>
          </CardContent>
        </Card>
      )}

      <Card data-testid="postprocess-card">
        <CardHeader>
          <CardTitle>{t('settings.postprocessTitle')}</CardTitle>
          {postprocess && (
            <Badge tone={postprocess.ok ? 'ok' : 'danger'}>
              {postprocess.checkpoint || '-'} · {postprocess.state}
            </Badge>
          )}
        </CardHeader>
        <CardContent className="space-y-3 text-xs">
          {!postprocess && <div className="text-muted-foreground">{t('common.loading')}</div>}
          {postprocess && (
            <>
              {postprocess.actuators.length > 0 && (
                <Table>
                  <thead>
                    <tr>
                      <Th>{t('settings.postprocessActuator')}</Th>
                      <Th>{t('settings.postprocessLimits')}</Th>
                      <Th>{t('settings.postprocessReady')}</Th>
                      <Th>{t('settings.postprocessSpan')}</Th>
                      <Th>{t('settings.postprocessOffset')}</Th>
                    </tr>
                  </thead>
                  <tbody>
                    {postprocess.actuators.map((act, index) => {
                      const r = ready[index]
                      const s = span[index]
                      const lo = act.limits?.[0]
                      const hi = act.limits?.[1]
                      const outOfLimits =
                        lo !== undefined && hi !== undefined && r !== undefined && s !== undefined
                          ? r - s < lo || r + s > hi
                          : false
                      return (
                        <tr key={act.name}>
                          <Td className="mono">{act.name}</Td>
                          <Td className="mono">{act.limits ? `${act.limits[0]}, ${act.limits[1]}` : '-'}</Td>
                          <Td className="mono">{ready[index] ?? '-'}</Td>
                          <Td className="mono">{span[index] ?? '-'}</Td>
                          <Td className={outOfLimits ? 'mono text-[var(--warn)]' : 'mono'}>
                            {offsets[index] ?? '-'}
                          </Td>
                        </tr>
                      )
                    })}
                  </tbody>
                </Table>
              )}
              <div className="grid gap-2 md:grid-cols-2">
                <label className="block space-y-1">
                  <span className="text-muted-foreground">
                    {t('settings.postprocessReady')} ({sourceLabel(sources.window)})
                  </span>
                  <Input value={readyText} onChange={(e) => setReadyText(e.target.value)} />
                </label>
                <label className="block space-y-1">
                  <span className="text-muted-foreground">
                    {t('settings.postprocessSpan')} ({sourceLabel(sources.window)})
                  </span>
                  <Input value={spanText} onChange={(e) => setSpanText(e.target.value)} />
                </label>
                <label className="block space-y-1">
                  <span className="text-muted-foreground">
                    {t('settings.postprocessOffset')} ({sourceLabel(sources.level_offset)})
                  </span>
                  <Input value={offsetText} onChange={(e) => setOffsetText(e.target.value)} />
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-muted-foreground">
                      EMA ({sourceLabel(sources.ema_alpha)})
                    </span>
                    <Input value={emaText} onChange={(e) => setEmaText(e.target.value)} />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-muted-foreground">
                      max_speed ({sourceLabel(sources.max_speed)})
                    </span>
                    <Input value={maxSpeedText} onChange={(e) => setMaxSpeedText(e.target.value)} />
                  </label>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button variant="outline" size="sm" onClick={importDefaults} disabled={busy}>
                  {t('settings.postprocessImport')}
                </Button>
                <Button variant="outline" size="sm" onClick={() => void calibratePreview()} disabled={busy}>
                  {t('settings.postprocessCalibratePreview')}
                </Button>
                <Button size="sm" onClick={() => void save()} disabled={busy}>
                  {t('common.save')}
                </Button>
                <Button variant="secondary" size="sm" onClick={() => void resetCalibration()} disabled={busy}>
                  {t('settings.postprocessReset')}
                </Button>
              </div>
              {postprocess.calibration?.present && (
                <div className="rounded-lg bg-muted px-3 py-2">
                  {t('settings.postprocessCalibrationInfo')}:{' '}
                  {postprocess.calibration.valid
                    ? `${t('settings.postprocessCalibrationValid')} · ${postprocess.calibration.calibrated_at ?? '-'}`
                    : `${t('settings.postprocessCalibrationInvalid')} (${postprocess.calibration.invalid_reason ?? '-'})`}
                </div>
              )}
              {preview && (
                <div className="space-y-2 rounded-lg bg-muted px-3 py-2">
                  <div className="font-semibold">{t('settings.postprocessPreview')}</div>
                  <div className="mono">
                    level_offset: {fmtNumbers(preview.level_offset) || '-'}
                  </div>
                  <div className="mono">stddev: {fmtNumbers(preview.stddev) || '-'}</div>
                  {preview.error && <div className="text-[var(--danger)]">{preview.error}</div>}
                  {preview.ok && !preview.applied && (
                    <Button size="sm" onClick={() => void applyCalibration()} disabled={busy}>
                      {t('settings.postprocessApplyCalibration')}
                    </Button>
                  )}
                </div>
              )}
              {postprocess.warnings.map((warning, index) => (
                <div key={index} className="text-[var(--warn)]">
                  {warning}
                </div>
              ))}
              {postprocess.errors.map((err, index) => (
                <div key={index} className="text-[var(--danger)]">
                  {err}
                </div>
              ))}
              {message && <div className="text-muted-foreground">{message}</div>}
            </>
          )}
        </CardContent>
      </Card>
      {!response && !error && <div className="text-sm text-muted-foreground">{t('common.loading')}</div>}
    </div>
  )
}
