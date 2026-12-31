import { useCallback, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { stationClient } from '@/lib/stationClient'
import type { StationConfigResponse } from '@/lib/types'

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

export function SettingsPage() {
  const { t } = useTranslation()
  const [response, setResponse] = useState<StationConfigResponse | null>(null)
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    try {
      const res = await stationClient.getConfig()
      setResponse(res)
      setError('')
    } catch (err) {
      setError(errorText(err))
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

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
      {!response && !error && <div className="text-sm text-muted-foreground">{t('common.loading')}</div>}
    </div>
  )
}
