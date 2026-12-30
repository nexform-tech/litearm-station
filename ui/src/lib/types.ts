export interface DriverInfo {
  mode: string
  name: string
  fault: string | null
  read_only: boolean
}

export interface StationInfo {
  state: string
  reason: string
  dry_run: boolean
  driver: DriverInfo
  q: number[]
  dq: number[]
  target: number[]
  limits: { span: number[]; low: number[]; high: number[] }
  ticks: number
  dropped_frames: number
  policy_errors: number
}

export interface PlatformInfo {
  device_id: string
  serial: string
  name?: string
  model?: string
  online: boolean
  lease_session: string
  lease_expires_at: string
  lease_remaining_s?: number
  heartbeat_rtt_ms: { p50: number; p95: number; max: number }
  last_error: string
  local?: boolean
}

export interface PolicyInfo {
  backend: string
  checkpoint: string
  requests: number
  retries: number
  failures: number
  rtt_p50_ms: number
  rtt_p95_ms: number
  rtt_max_ms: number
  deadline_miss_pct: number
}

export interface StationSnapshot {
  t: 'state'
  ts: number
  station: StationInfo
  platform: PlatformInfo
  policy: PolicyInfo
  cameras: string[]
}

export interface LogEntry {
  t?: 'log'
  seq: number
  ts: number
  time?: string
  level: string
  category: string
  message: string
  fields?: Record<string, unknown>
}

export interface HelloFrame {
  t: 'hello'
  protocol: number
  version: string
  capabilities: string[]
  topics: string[]
}

export interface AuthStatus {
  configured: boolean
  api_url: string
  gateway_url: string
  data_url: string
  api_key: string
  credentials_path?: string
  tenant?: { id?: string; name?: string; slug?: string }
  key?: { id?: string; name?: string; prefix?: string; scopes?: string[] }
  error?: string
}

export interface DeviceRecord {
  id: string
  serial?: string
  name?: string
  status?: string
  registered_via?: string
  registered_at?: string | null
  first_registered_by_key_id?: string | null
  registered_by_key_changed_at?: string | null
  last_seen_at?: string | null
  model?: string
  capabilities?: Record<string, unknown> | null
}

export interface CurrentDeviceStatus {
  configured: { id: string; serial: string; name: string; model: string }
  platform: DeviceRecord | null
  checked: boolean
  consistent: boolean
  warnings: string[]
  check_error?: string
}

export interface BindDeviceResult {
  ok: boolean
  device: DeviceRecord
  config: Record<string, unknown>
  restarted: boolean
  state: string
  message: string
}

export interface ControlResult {
  ok: boolean
  action: string
  state: string
  message: string
}

export interface StationConfigResponse {
  config: Record<string, unknown>
  credentials: {
    configured: boolean
    api_key: string
    api_url: string
    gateway_url: string
    data_url: string
  }
  paths: { config: string; credentials: string; logs: string }
}
