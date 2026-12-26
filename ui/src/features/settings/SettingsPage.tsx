import { useCallback, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { parse as parseYaml } from 'yaml'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input, Textarea } from '@/components/ui/input'
import { stationClient } from '@/lib/stationClient'
import type { StationConfigResponse } from '@/lib/types'

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

function ArrayField({ value, onChange }: { value: unknown; onChange: (next: unknown) => void }) {
  const { t } = useTranslation()
  const initial = value === null || value === undefined ? '' : JSON.stringify(value)
  const [text, setText] = useState(initial)
  const [error, setError] = useState('')

  const handle = (next: string) => {
    setText(next)
    if (!next.trim()) {
      setError('')
      onChange(null)
      return
    }
    try {
      const parsed = parseYaml(next)
      setError('')
      onChange(parsed)
    } catch (err) {
      setError(errorText(err))
    }
  }

  return (
    <div className="space-y-1">
      <Textarea
        value={text}
        onChange={(e) => handle(e.target.value)}
        placeholder={t('settings.emptyArray')}
        className="mono min-h-14 text-xs"
      />
      {error && <div className="text-[0.65rem] text-[var(--danger)]">{error}</div>}
    </div>
  )
}

interface EditorProps {
  value: unknown
  onChange: (next: unknown) => void
  depth?: number
}

function ConfigEditor({ value, onChange, depth = 0 }: EditorProps) {
  if (value === null || value === undefined || Array.isArray(value)) {
    return <ArrayField value={value} onChange={onChange} />
  }
  if (typeof value === 'object') {
    return (
      <div className={depth === 0 ? 'space-y-4' : 'space-y-2 rounded-lg border border-border bg-muted/40 p-3'}>
        {Object.entries(value as Record<string, unknown>).map(([key, child]) => (
          <div key={key} className={child !== null && typeof child === 'object' && !Array.isArray(child) ? 'space-y-2' : 'grid grid-cols-[minmax(7rem,14rem)_1fr] items-center gap-2'}>
            <div className="text-xs font-medium text-muted-foreground">{key}</div>
            <ConfigEditor
              value={child}
              depth={depth + 1}
              onChange={(next) =>
                onChange({ ...(value as Record<string, unknown>), [key]: next })
              }
            />
          </div>
        ))}
      </div>
    )
  }
  if (typeof value === 'number') {
    return (
      <Input
        type="number"
        step="any"
        value={Number.isFinite(value) ? value : 0}
        onChange={(e) => {
          const parsed = Number(e.target.value)
          onChange(Number.isNaN(parsed) ? 0 : parsed)
        }}
        className="mono h-8 max-w-64 text-xs"
      />
    )
  }
  if (typeof value === 'boolean') {
    return (
      <input
        type="checkbox"
        checked={value}
        onChange={(e) => onChange(e.target.checked)}
        className="size-4 accent-[var(--accent)]"
      />
    )
  }
  return (
    <Input
      value={String(value)}
      onChange={(e) => onChange(e.target.value)}
      className="mono h-8 max-w-xl text-xs"
    />
  )
}

export function SettingsPage() {
  const { t } = useTranslation()
  const [response, setResponse] = useState<StationConfigResponse | null>(null)
  const [draft, setDraft] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [reloadKey, setReloadKey] = useState(0)

  const load = useCallback(async () => {
    try {
      const res = await stationClient.getConfig()
      setResponse(res)
      setDraft(JSON.parse(JSON.stringify(res.config)) as Record<string, unknown>)
      setError('')
      setReloadKey((k) => k + 1)
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const onSave = async () => {
    if (!draft) return
    setBusy(true)
    setError('')
    try {
      const res = await stationClient.updateConfig(draft)
      setDraft(res.config)
      setReloadKey((k) => k + 1)
      toast.success(res.restart_required ? t('settings.savedRestart') : t('settings.saved'))
    } catch (err) {
      const message = errorText(err)
      setError(`${t('settings.validationError')}: ${message}`)
      toast.error(`${t('settings.saveFailed')}: ${message}`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-lg font-semibold">{t('settings.title')}</h1>
        <div className="flex gap-2">
          <Button variant="outline" onClick={() => void load()} disabled={busy}>
            {t('settings.reset')}
          </Button>
          <Button onClick={() => void onSave()} disabled={busy || !draft}>
            {t('settings.save')}
          </Button>
        </div>
      </div>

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

      {draft && (
        <Card>
          <CardHeader>
            <CardTitle>station.yaml</CardTitle>
          </CardHeader>
          <CardContent>
            <ConfigEditor
              key={reloadKey}
              value={draft}
              onChange={(next) => setDraft(next as Record<string, unknown>)}
            />
          </CardContent>
        </Card>
      )}
      {!draft && !error && <div className="text-sm text-muted-foreground">{t('common.loading')}</div>}
    </div>
  )
}
