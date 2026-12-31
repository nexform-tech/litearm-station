import { logStore as defaultLogStore, type LogStore } from './logStore'
import type {
  AuthStatus,
  BindDeviceResult,
  ControlResult,
  CurrentDeviceStatus,
  DeviceRecord,
  HelloFrame,
  LogEntry,
  StationConfigResponse,
  StationSnapshot,
  ModelsResponse,
  PostprocessInfo,
  PostprocessCalibrationResult,
} from './types'

export interface StationView {
  connected: boolean
  hello: HelloFrame | null
  snapshot: StationSnapshot | null
  lastError: string
}

export interface WebSocketLike {
  onopen: ((ev: Event) => void) | null
  onmessage: ((ev: MessageEvent) => void) | null
  onclose: ((ev: CloseEvent) => void) | null
  onerror: ((ev: Event) => void) | null
  readyState: number
  send(data: string): void
  close(): void
}

export interface StationClientOptions {
  wsUrl?: string
  createSocket?: (url: string) => WebSocketLike
  fetchImpl?: typeof fetch
  logStore?: LogStore
  autoReconnect?: boolean
  reconnectMinMs?: number
  reconnectMaxMs?: number
}

const WS_OPEN = 1

/** Derive the WebSocket URL from the page origin (daemon serves UI and /ws on the same host). */
export function defaultWsUrl(): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}/ws`
}

export class StationClient {
  private wsUrl: string
  private createSocket: (url: string) => WebSocketLike
  private fetchImpl: typeof fetch
  readonly logs: LogStore
  private autoReconnect: boolean
  private reconnectMinMs: number
  private reconnectMaxMs: number

  private socket: WebSocketLike | null = null
  private manualClose = false
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null
  private backoffMs: number
  private listeners = new Set<() => void>()
  private view: StationView = { connected: false, hello: null, snapshot: null, lastError: '' }

  constructor(options: StationClientOptions = {}) {
    this.wsUrl = options.wsUrl ?? defaultWsUrl()
    this.createSocket =
      options.createSocket ?? ((url: string) => new WebSocket(url) as unknown as WebSocketLike)
    this.fetchImpl = options.fetchImpl ?? ((input, init) => fetch(input, init))
    this.logs = options.logStore ?? defaultLogStore
    this.autoReconnect = options.autoReconnect ?? true
    this.reconnectMinMs = options.reconnectMinMs ?? 1000
    this.reconnectMaxMs = options.reconnectMaxMs ?? 10000
    this.backoffMs = this.reconnectMinMs
  }

  getView = (): StationView => this.view

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private setView(patch: Partial<StationView>): void {
    this.view = { ...this.view, ...patch }
    for (const listener of this.listeners) listener()
  }

  connect(): void {
    if (this.socket && (this.socket.readyState === 0 || this.socket.readyState === WS_OPEN)) return
    this.manualClose = false
    this.clearReconnect()
    let socket: WebSocketLike
    try {
      socket = this.createSocket(this.wsUrl)
    } catch (err) {
      this.setView({ connected: false, lastError: `connect failed: ${String(err)}` })
      this.scheduleReconnect()
      return
    }
    this.socket = socket
    socket.onopen = () => {
      if (this.socket !== socket) return
      this.backoffMs = this.reconnectMinMs
      this.setView({ connected: true, lastError: '' })
      this.send({ t: 'connect' })
    }
    socket.onmessage = (ev: MessageEvent) => {
      if (this.socket !== socket) return
      this.handleMessage(ev.data)
    }
    socket.onclose = () => {
      if (this.socket !== socket) return
      this.socket = null
      this.setView({ connected: false })
      if (!this.manualClose) this.scheduleReconnect()
    }
    socket.onerror = () => {
      if (this.socket !== socket) return
      this.setView({ lastError: 'connection error' })
    }
  }

  disconnect(): void {
    this.manualClose = true
    this.clearReconnect()
    const socket = this.socket
    this.socket = null
    if (socket) {
      socket.onopen = null
      socket.onmessage = null
      socket.onclose = null
      socket.onerror = null
      try {
        socket.close()
      } catch {
        // ignore
      }
    }
    this.setView({ connected: false })
  }

  handleMessage(raw: unknown): void {
    let msg: Record<string, unknown>
    try {
      msg = typeof raw === 'string' ? JSON.parse(raw) : (raw as Record<string, unknown>)
    } catch {
      this.setView({ lastError: 'invalid frame from daemon' })
      return
    }
    if (!msg || typeof msg !== 'object') return
    switch (msg.t) {
      case 'hello':
        this.setView({ hello: msg as unknown as HelloFrame, lastError: '' })
        break
      case 'state':
        this.setView({ snapshot: msg as unknown as StationSnapshot, lastError: '' })
        break
      case 'log':
        this.logs.add(msg as unknown as LogEntry)
        break
      case 'error':
        this.setView({ lastError: String(msg.message ?? 'command failed') })
        break
      default:
        break
    }
  }

  send(payload: Record<string, unknown>): boolean {
    const socket = this.socket
    if (!socket || socket.readyState !== WS_OPEN) {
      this.setView({ lastError: 'not connected to daemon' })
      return false
    }
    try {
      socket.send(JSON.stringify(payload))
      return true
    } catch (err) {
      this.setView({ lastError: `send failed: ${String(err)}` })
      return false
    }
  }

  command(action: string): boolean {
    return this.send({ t: 'control', action })
  }

  subscribeTopics(topics: string[]): boolean {
    return this.send({ t: 'subscribe', topics })
  }

  private scheduleReconnect(): void {
    if (!this.autoReconnect || this.reconnectTimer) return
    const delay = this.backoffMs
    this.backoffMs = Math.min(this.reconnectMaxMs, this.backoffMs * 2)
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null
      this.connect()
    }, delay)
  }

  private clearReconnect(): void {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
  }

  // -- HTTP ------------------------------------------------------------------

  async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = { Accept: 'application/json' }
    if (init.body !== undefined) headers['Content-Type'] = 'application/json'
    const response = await this.fetchImpl(path, { ...init, headers: { ...headers, ...(init.headers as Record<string, string> | undefined) } })
    const text = await response.text()
    let payload: unknown = null
    if (text) {
      try {
        payload = JSON.parse(text)
      } catch {
        payload = text
      }
    }
    if (!response.ok) {
      let message = `HTTP ${response.status}`
      if (payload && typeof payload === 'object' && 'detail' in payload) {
        const detail = (payload as { detail: unknown }).detail
        if (typeof detail === 'string') message = detail
        else if (detail && typeof detail === 'object' && 'message' in detail) {
          message = String((detail as { message: unknown }).message)
        } else message = JSON.stringify(detail)
      } else if (typeof payload === 'string' && payload) {
        message = payload
      }
      throw new Error(message)
    }
    return payload as T
  }

  private post<T>(path: string, body: unknown): Promise<T> {
    return this.request<T>(path, { method: 'POST', body: JSON.stringify(body) })
  }

  health() {
    return this.request<{ ok: boolean; ui: boolean; connected: boolean; state: string; version: string }>('/api/health')
  }

  meta() {
    return this.request<{
      version: string
      driver_modes: string[]
      policy_backends: string[]
      safe_stop_modes: string[]
      control_actions: string[]
    }>('/api/meta')
  }

  authStatus() {
    return this.request<AuthStatus>('/api/auth/status')
  }

  login(body: { api_key: string; api_url?: string; gateway_url?: string; data_url?: string }) {
    return this.post<{ tenant?: Record<string, unknown>; key?: Record<string, unknown>; api_url: string; api_key: string }>(
      '/api/auth/login',
      body,
    )
  }

  listDevices() {
    return this.request<{ devices: DeviceRecord[] }>('/api/devices')
  }

  currentDevice() {
    return this.request<CurrentDeviceStatus>('/api/devices/current')
  }

  /** Switch the locally controlled device to an existing platform device (no platform write). */
  bindDevice(deviceId: string) {
    return this.post<BindDeviceResult>('/api/devices/bind', { device_id: deviceId })
  }

  discovery() {
    return this.request<{ serial_ports: string[]; cameras: string[] }>('/api/discovery')
  }

  setupDryRun(body: Record<string, unknown>) {
    return this.post<{ ok: boolean; error?: string; output?: string[]; result?: Record<string, unknown> }>(
      '/api/setup/dry-run',
      body,
    )
  }

  setupRegister(body: Record<string, unknown>) {
    return this.post<{ device?: DeviceRecord; output?: string[]; restarted?: boolean; config?: Record<string, unknown> }>(
      '/api/setup/register',
      body,
    )
  }

  control(action: string) {
    return this.post<ControlResult>('/api/control', { action })
  }

  getConfig() {
    return this.request<StationConfigResponse>('/api/config')
  }

  updateConfig(config: Record<string, unknown>) {
    return this.post<{ saved: boolean; restart_required: boolean; config: Record<string, unknown> }>('/api/config', {
      config,
    })
  }

  getLogs(params: { limit?: number; level?: string; category?: string; q?: string } = {}) {
    const search = new URLSearchParams()
    if (params.limit !== undefined) search.set('limit', String(params.limit))
    if (params.level) search.set('level', params.level)
    if (params.category) search.set('category', params.category)
    if (params.q) search.set('q', params.q)
    const query = search.toString()
    return this.request<{ entries: LogEntry[]; seq: number }>(`/api/logs${query ? `?${query}` : ''}`)
  }

  exportData(body: Record<string, unknown>) {
    return this.post<{ path: string; bytes: number }>('/api/export', body)
  }

  restartService() {
    return this.post<{ ok: boolean; state: string; message?: string }>('/api/service/restart', {})
  }

  listModels(params: { all?: boolean; refresh?: boolean } = {}) {
    const search = new URLSearchParams()
    if (params.all) search.set('all', 'true')
    if (params.refresh) search.set('refresh', 'true')
    const query = search.toString()
    return this.request<ModelsResponse>(`/api/models${query ? `?${query}` : ''}`)
  }

  getPolicyPostprocess() {
    return this.request<PostprocessInfo>('/api/policy/postprocess')
  }

  updatePolicyPostprocess(body: Record<string, unknown>) {
    return this.post<PostprocessInfo>('/api/policy/postprocess', body)
  }

  calibratePolicyPostprocess(body: { duration_s?: number; apply?: boolean; dry_preview?: boolean; checkpoint?: string | null }) {
    return this.post<PostprocessCalibrationResult>('/api/policy/postprocess/calibrate', body)
  }

  deletePostprocessCalibration() {
    return this.request<{ ok: boolean; deleted: boolean; device_id: string; postprocess: PostprocessInfo }>(
      '/api/policy/postprocess/calibration',
      { method: 'DELETE' },
    )
  }
}

export const stationClient = new StationClient()
