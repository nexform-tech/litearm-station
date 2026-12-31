import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { RefreshCw, Wand2 } from 'lucide-react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { Table, Td, Th } from '@/components/ui/table'
import { stationClient } from '@/lib/stationClient'
import { useStation } from '@/lib/useStation'
import { cn } from '@/lib/utils'
import type { AuthStatus, DeviceRecord, ModelRecord, StationConfigResponse } from '@/lib/types'

interface WizardState {
  serial: string
  name: string
  model: string
  driver_mode: string
  port: string
  checkpoint: string
  cameras: string
}

const EMPTY_WIZARD: WizardState = {
  serial: '',
  name: '',
  model: '',
  driver_mode: 'real',
  port: '',
  checkpoint: '',
  cameras: '',
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

function wizardFromConfig(cfg: StationConfigResponse['config']): WizardState {
  const robot = (cfg.robot ?? {}) as Record<string, unknown>
  const driver = (cfg.driver ?? {}) as Record<string, unknown>
  const policy = (cfg.policy ?? {}) as Record<string, unknown>
  const arms = (cfg.arms ?? {}) as Record<string, Record<string, unknown>>
  const cameras = (cfg.cameras ?? {}) as Record<string, Record<string, unknown>>
  const firstArm = Object.values(arms)[0] ?? {}
  const cameraSpec = Object.entries(cameras)
    .map(([name, cam]) => `${name}=${String(cam.device ?? '')}`)
    .join(', ')
  return {
    serial: String(robot.serial ?? ''),
    name: String(robot.name ?? ''),
    model: String(robot.model ?? ''),
    driver_mode: String(driver.mode ?? 'real'),
    port: String(firstArm.port ?? ''),
    checkpoint: String(policy.checkpoint ?? ''),
    cameras: cameraSpec,
  }
}

function statusTone(status?: string): 'ok' | 'warn' | 'danger' | 'neutral' | 'info' {
  switch ((status ?? '').toUpperCase()) {
    case 'ONLINE':
      return 'ok'
    case 'BUSY':
      return 'info'
    case 'ERROR':
      return 'danger'
    case 'OFFLINE':
      return 'neutral'
    default:
      return 'warn'
  }
}

export function DevicesPage() {
  const { t } = useTranslation()
  const { snapshot } = useStation()
  const currentDeviceId = snapshot?.platform.device_id ?? ''
  const currentSerial = snapshot?.platform.serial ?? ''
  const [auth, setAuth] = useState<AuthStatus | null>(null)
  const [devices, setDevices] = useState<DeviceRecord[]>([])
  const [devicesError, setDevicesError] = useState('')
  const [ports, setPorts] = useState<string[]>([])
  const [cameras, setCameras] = useState<string[]>([])
  const [driverModes, setDriverModes] = useState<string[]>([])
  const [models, setModels] = useState<ModelRecord[]>([])
  const [modelsError, setModelsError] = useState('')
  const [loginForm, setLoginForm] = useState({ api_key: '', api_url: '', gateway_url: '', data_url: '' })
  const [wizard, setWizard] = useState<WizardState>(EMPTY_WIZARD)
  const [dryRunOutput, setDryRunOutput] = useState<string[]>([])
  const [registerResult, setRegisterResult] = useState<string>('')
  const [boundRegisteredAt, setBoundRegisteredAt] = useState<string>('')
  const [confirmRegister, setConfirmRegister] = useState(false)
  const [busy, setBusy] = useState(false)
  const wizardPrefilled = useRef(false)

  const loadAuth = useCallback(async () => {
    try {
      const status = await stationClient.authStatus()
      setAuth(status)
      setLoginForm((prev) => ({
        ...prev,
        api_url: prev.api_url || status.api_url || '',
        gateway_url: prev.gateway_url || status.gateway_url || '',
        data_url: prev.data_url || status.data_url || '',
      }))
      return status
    } catch (err) {
      toast.error(errorText(err))
      return null
    }
  }, [])

  const loadDevices = useCallback(async () => {
    try {
      const res = await stationClient.listDevices()
      setDevices(res.devices ?? [])
      setDevicesError('')
    } catch (err) {
      setDevicesError(errorText(err))
    }
  }, [])

  const loadModels = useCallback(async () => {
    try {
      const res = await stationClient.listModels()
      if (res.ok) {
        setModels(res.models ?? [])
        setModelsError('')
      } else {
        setModels([])
        setModelsError(res.error?.message ?? 'model list failed')
      }
    } catch (err) {
      setModelsError(errorText(err))
    }
  }, [])

  useEffect(() => {
    void (async () => {
      const status = await loadAuth()
      const [disc, cfg, meta] = await Promise.allSettled([
        stationClient.discovery(),
        stationClient.getConfig(),
        stationClient.meta(),
      ])
      if (disc.status === 'fulfilled') {
        setPorts(disc.value.serial_ports ?? [])
        setCameras(disc.value.cameras ?? [])
      }
      if (meta.status === 'fulfilled') setDriverModes(meta.value.driver_modes ?? [])
      if (cfg.status === 'fulfilled' && !wizardPrefilled.current) {
        wizardPrefilled.current = true
        setWizard(wizardFromConfig(cfg.value.config))
      }
      if (status?.configured) {
        await loadDevices()
        await loadModels()
      }
    })()
  }, [loadAuth, loadDevices, loadModels])

  useEffect(() => {
    if (!auth?.configured) return
    const timer = setInterval(() => void loadDevices(), 5000)
    return () => clearInterval(timer)
  }, [auth?.configured, loadDevices])

  const onLogin = async (event: FormEvent) => {
    event.preventDefault()
    if (!loginForm.api_key.trim()) return
    setBusy(true)
    try {
      await stationClient.login({
        api_key: loginForm.api_key.trim(),
        api_url: loginForm.api_url.trim(),
        gateway_url: loginForm.gateway_url.trim(),
        data_url: loginForm.data_url.trim(),
      })
      toast.success(t('devices.loginOk'))
      setLoginForm((prev) => ({ ...prev, api_key: '' }))
      await loadAuth()
      await loadDevices()
      setRegisterResult('')
      setBoundRegisteredAt('')
    } catch (err) {
      toast.error(`${t('devices.loginFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const wizardPayload = () => ({
    serial: wizard.serial.trim(),
    name: wizard.name.trim(),
    model: wizard.model.trim(),
    driver_mode: wizard.driver_mode,
    port: wizard.port.trim(),
    checkpoint: wizard.checkpoint.trim(),
    cameras: wizard.cameras.trim() || null,
  })

  const isUpdateBinding =
    Boolean(currentDeviceId) &&
    wizard.serial.trim() !== '' &&
    wizard.serial.trim() === currentSerial.trim()

  const onDryRun = async () => {
    setBusy(true)
    setDryRunOutput([])
    try {
      const res = await stationClient.setupDryRun(wizardPayload())
      setDryRunOutput(res.output ?? (res.error ? [res.error] : []))
      if (res.ok) toast.success(t('devices.dryRunOk'))
      else toast.error(`${t('devices.dryRunFailed')}: ${res.error ?? ''}`)
    } catch (err) {
      toast.error(`${t('devices.dryRunFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const onRegister = async () => {
    setBusy(true)
    setRegisterResult('')
    try {
      const res = await stationClient.setupRegister(wizardPayload())
      const deviceId = res.device?.id ?? ''
      setRegisterResult(deviceId)
      setBoundRegisteredAt(String(res.device?.registered_at ?? ''))
      toast.success(`${isUpdateBinding ? t('devices.bindingUpdated') : t('devices.registered')}: ${deviceId}`)
      setDryRunOutput(res.output ?? [])
      await loadAuth()
      await loadDevices()
    } catch (err) {
      toast.error(`${t('devices.registrationFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const onBind = async (device: DeviceRecord) => {
    setBusy(true)
    try {
      const res = await stationClient.bindDevice(device.id)
      if (res.ok) {
        toast.success(`${t('devices.boundOk')}: ${device.name || device.serial || device.id}`)
      } else {
        toast.error(`${t('devices.bindFailed')}: ${res.message}`)
      }
      await loadDevices()
    } catch (err) {
      toast.error(`${t('devices.bindFailed')}: ${errorText(err)}`)
    } finally {
      setBusy(false)
    }
  }

  const field = (key: keyof WizardState) => ({
    value: wizard[key],
    onChange: (e: { target: { value: string } }) => setWizard((prev) => ({ ...prev, [key]: e.target.value })),
  })

  return (
    <div className="space-y-4">
      <h1 className="text-lg font-semibold">{t('devices.title')}</h1>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>{t('devices.loginTitle')}</CardTitle>
            <Badge tone={auth?.configured ? 'ok' : 'warn'}>
              {auth?.configured ? t('devices.configured') : t('devices.notConfigured')}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            {auth && (
              <dl className="grid grid-cols-[8rem_1fr] gap-x-2 gap-y-1">
                <dt className="text-muted-foreground">{t('devices.tenant')}</dt>
                <dd className="mono">{auth.tenant?.slug ?? auth.tenant?.name ?? '-'}</dd>
                <dt className="text-muted-foreground">{t('devices.keyPrefix')}</dt>
                <dd className="mono">{auth.key?.prefix ?? auth.api_key ?? '-'}</dd>
                <dt className="text-muted-foreground">{t('devices.scopes')}</dt>
                <dd className="mono">{(auth.key?.scopes ?? []).join(', ') || '-'}</dd>
                <dt className="text-muted-foreground">{t('devices.apiUrl')}</dt>
                <dd className="mono break-all">{auth.api_url}</dd>
                <dt className="text-muted-foreground">{t('devices.credentialsPath')}</dt>
                <dd className="mono break-all">{auth.credentials_path || '-'}</dd>
                {auth.error && (
                  <>
                    <dt className="text-muted-foreground">{t('common.error')}</dt>
                    <dd className="text-[var(--danger)]">{auth.error}</dd>
                  </>
                )}
              </dl>
            )}
            <form onSubmit={onLogin} className="space-y-2 border-t border-border pt-3">
              <label className="block space-y-1">
                <span className="text-muted-foreground">{t('devices.apiKey')}</span>
                <Input
                  type="password"
                  autoComplete="off"
                  placeholder={t('devices.apiKeyPlaceholder')}
                  value={loginForm.api_key}
                  onChange={(e) => setLoginForm((prev) => ({ ...prev, api_key: e.target.value }))}
                />
              </label>
              <div className="grid gap-2 md:grid-cols-3">
                <label className="block space-y-1">
                  <span className="text-muted-foreground">{t('devices.apiUrl')}</span>
                  <Input value={loginForm.api_url} onChange={(e) => setLoginForm((prev) => ({ ...prev, api_url: e.target.value }))} />
                </label>
                <label className="block space-y-1">
                  <span className="text-muted-foreground">{t('devices.gatewayUrl')}</span>
                  <Input value={loginForm.gateway_url} onChange={(e) => setLoginForm((prev) => ({ ...prev, gateway_url: e.target.value }))} />
                </label>
                <label className="block space-y-1">
                  <span className="text-muted-foreground">{t('devices.dataUrl')}</span>
                  <Input value={loginForm.data_url} onChange={(e) => setLoginForm((prev) => ({ ...prev, data_url: e.target.value }))} />
                </label>
              </div>
              <Button type="submit" disabled={busy || !loginForm.api_key.trim()}>
                {t('devices.updateLogin')}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-1.5">
              <Wand2 className="size-4" />
              {t('devices.wizardTitle')}
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-xs">
            <div className="grid gap-2 md:grid-cols-2">
              <label className="block space-y-1">
                <span className="text-muted-foreground">{t('devices.serial')}</span>
                <Input {...field('serial')} />
                <span className="block text-[0.65rem] text-muted-foreground">{t('devices.serialHint')}</span>
              </label>
              <label className="block space-y-1">
                <span className="text-muted-foreground">{t('devices.name')}</span>
                <Input {...field('name')} />
              </label>
              <label className="block space-y-1">
                <span className="text-muted-foreground">{t('devices.model')}</span>
                <Input {...field('model')} />
              </label>
              <label className="block space-y-1">
                <span className="text-muted-foreground">{t('devices.driverMode')}</span>
                <select
                  className="h-9 w-full rounded-lg border border-border bg-background px-2 text-sm text-foreground"
                  value={wizard.driver_mode}
                  onChange={(e) => setWizard((prev) => ({ ...prev, driver_mode: e.target.value }))}
                >
                  {[...new Set([wizard.driver_mode, ...driverModes])].filter(Boolean).map((mode) => (
                    <option key={mode} value={mode}>
                      {mode}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block space-y-1">
                <span className="text-muted-foreground">{t('devices.port')}</span>
                <Input list="serial-ports" {...field('port')} />
                <datalist id="serial-ports">
                  {ports.map((p) => (
                    <option key={p} value={p} />
                  ))}
                </datalist>
                <span className="block text-[0.65rem] text-muted-foreground">
                  {t('devices.discoveredPorts')}: {ports.join(', ') || t('common.none')}
                </span>
              </label>
              <label className="block space-y-1">
                <span className="text-muted-foreground">{t('devices.checkpoint')}</span>
                <Input list="platform-models" {...field('checkpoint')} />
                <datalist id="platform-models">
                  {models.map((model) => (
                    <option
                      key={model.id}
                      value={model.id}
                      label={`${model.compatible ? t('devices.modelCompatible') : t('devices.modelIncompatible')}${
                        model.reasons.length ? `: ${model.reasons.join('; ')}` : ''
                      }`}
                    />
                  ))}
                </datalist>
                {models.length > 0 && (
                  <select
                    className="h-9 w-full rounded-lg border border-border bg-background px-2 text-sm text-foreground"
                    value={models.some((m) => m.id === wizard.checkpoint) ? wizard.checkpoint : ''}
                    onChange={(e) => setWizard((prev) => ({ ...prev, checkpoint: e.target.value }))}
                  >
                    <option value="">{t('devices.modelSelectPlaceholder')}</option>
                    {models.map((model) => (
                      <option
                        key={model.id}
                        value={model.id}
                        title={model.reasons.join('; ')}
                      >
                        {model.id} · {model.embodiment ?? '-'} · {model.action_space} ·{' '}
                        {model.compatible ? t('devices.modelCompatible') : `${t('devices.modelIncompatible')} (${model.reasons.join('; ')})`}
                      </option>
                    ))}
                  </select>
                )}
                {modelsError && <span className="block text-[0.65rem] text-[var(--warn)]">{modelsError}</span>}
              </label>
            </div>
            <label className="block space-y-1">
              <span className="text-muted-foreground">{t('devices.cameras')}</span>
              <Input list="discovered-cameras" {...field('cameras')} />
              <datalist id="discovered-cameras">
                {cameras.map((c) => (
                  <option key={c} value={c} />
                ))}
              </datalist>
              <span className="block text-[0.65rem] text-muted-foreground">
                {t('devices.discoveredCameras')}: {cameras.join(', ') || t('common.none')}
              </span>
            </label>
            <div className="flex flex-wrap gap-2 pt-1">
              <Button variant="outline" onClick={onDryRun} disabled={busy}>
                {t('devices.dryRunTest')}
              </Button>
              <Button onClick={() => setConfirmRegister(true)} disabled={busy || !wizard.serial.trim()}>
                {isUpdateBinding ? t('devices.updateBinding') : t('devices.saveAndRegister')}
              </Button>
            </div>
            <p className="text-[0.65rem] leading-4 text-muted-foreground">{t('devices.keyRotationHint')}</p>
            {dryRunOutput.length > 0 && (
              <pre className="mono max-h-32 overflow-auto rounded-lg bg-muted p-2 text-[0.65rem]">{dryRunOutput.join('\n')}</pre>
            )}
            {registerResult && (
              <Badge tone="ok">
                device id: {registerResult}
                {boundRegisteredAt ? ` · ${boundRegisteredAt}` : ''}
              </Badge>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>{t('devices.devicesTitle')}</CardTitle>
          <Button variant="ghost" size="sm" onClick={() => void loadDevices()} disabled={!auth?.configured}>
            <RefreshCw className="size-3.5" />
            {t('devices.refreshDevices')}
          </Button>
        </CardHeader>
        <CardContent className="p-0">
          {devicesError && <div className="p-4 text-xs text-[var(--danger)]">{devicesError}</div>}
          {!devicesError && devices.length === 0 && (
            <div className="p-4 text-xs text-muted-foreground">{t('devices.noDevices')}</div>
          )}
          {devices.length > 0 && (
            <Table>
              <thead>
                <tr>
                  <Th>{t('devices.colId')}</Th>
                  <Th>{t('devices.colName')}</Th>
                  <Th>{t('devices.colSerial')}</Th>
                  <Th>{t('devices.colStatus')}</Th>
                  <Th>{t('devices.colRegisteredAt')}</Th>
                  <Th>{t('devices.colVia')}</Th>
                  <Th>{t('devices.colLastSeen')}</Th>
                  <Th>{t('devices.colCapabilities')}</Th>
                  <Th>{t('devices.colCurrent')}</Th>
                  <Th>{t('devices.colActions')}</Th>
                </tr>
              </thead>
              <tbody>
                {devices.map((device) => {
                  const isCurrent = device.id === currentDeviceId
                  return (
                  <tr key={device.id} className={cn(isCurrent && 'bg-[var(--accent-soft)]/40')}>
                    <Td className="mono text-xs">{device.id}</Td>
                    <Td>{device.name ?? '-'}</Td>
                    <Td className="mono text-xs">{device.serial ?? '-'}</Td>
                    <Td>
                      <Badge tone={statusTone(device.status)}>{device.status ?? '-'}</Badge>
                    </Td>
                    <Td className="mono text-xs">
                      {device.registered_at ?? '-'}
                      {device.registered_by_key_changed_at ? (
                        <div className="text-[0.65rem] text-muted-foreground">
                          {t('devices.keyChangedAt')} {device.registered_by_key_changed_at}
                        </div>
                      ) : null}
                    </Td>
                    <Td className="text-xs">{device.registered_via ?? '-'}</Td>
                    <Td className="mono text-xs">{device.last_seen_at ?? '-'}</Td>
                    <Td className="mono max-w-xs truncate text-[0.65rem]">
                      {device.capabilities ? JSON.stringify(device.capabilities) : '-'}
                    </Td>
                    <Td>
                      {isCurrent ? (
                        <Badge tone="ok">{t('devices.currentBadge')}</Badge>
                      ) : (
                        <span className="text-xs text-muted-foreground">-</span>
                      )}
                    </Td>
                    <Td>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => void onBind(device)}
                        disabled={busy || isCurrent || !auth?.configured}
                      >
                        {t('devices.bindDevice')}
                      </Button>
                    </Td>
                  </tr>
                  )
                })}
              </tbody>
            </Table>
          )}
        </CardContent>
      </Card>

      <Dialog open={confirmRegister} onOpenChange={setConfirmRegister}>
        <DialogContent>
          <DialogTitle>
            {isUpdateBinding ? t('devices.updateConfirmTitle') : t('devices.registerConfirmTitle')}
          </DialogTitle>
          <DialogDescription>
            {isUpdateBinding ? t('devices.updateConfirmBody') : t('devices.registerConfirmBody')}{' '}
            <span className="mono text-foreground">
              {wizard.serial.trim()}
              {wizard.name.trim() ? ` / ${wizard.name.trim()}` : ''}
            </span>
          </DialogDescription>
          <div className="mt-4 flex justify-end gap-2">
            <Button variant="outline" onClick={() => setConfirmRegister(false)}>
              {t('common.cancel')}
            </Button>
            <Button
              onClick={() => {
                setConfirmRegister(false)
                void onRegister()
              }}
              disabled={busy}
            >
              {t('common.confirm')}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  )
}
