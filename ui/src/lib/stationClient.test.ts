import { describe, expect, it, vi } from 'vitest'
import { LogStore } from './logStore'
import { StationClient, type WebSocketLike } from './stationClient'
import type { StationSnapshot } from './types'

class FakeSocket implements WebSocketLike {
  readyState = 0
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  sent: string[] = []
  closed = false

  send(data: string): void {
    this.sent.push(data)
  }

  close(): void {
    this.closed = true
    this.readyState = 3
  }

  open(): void {
    this.readyState = 1
    this.onopen?.(new Event('open'))
  }

  emit(payload: unknown): void {
    this.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent)
  }

  drop(): void {
    this.readyState = 3
    this.onclose?.({} as CloseEvent)
  }
}

const snapshot: StationSnapshot = {
  t: 'state',
  ts: 1.5,
  station: {
    state: 'running',
    reason: '',
    dry_run: false,
    driver: { mode: 'fake', name: 'fake', fault: null, read_only: false },
    q: [0, 0, 0, 0, 0, 0, 0],
    dq: [0, 0, 0, 0, 0, 0, 0],
    target: [0, 0, 0, 0, 0, 0, 0],
    limits: { span: [1, 1, 1, 1, 1, 1, 1], low: [-1, -1, -1, -1, -1, -1, -1], high: [1, 1, 1, 1, 1, 1, 1] },
    ticks: 10,
    dropped_frames: 0,
    policy_errors: 0,
  },
  platform: {
    device_id: 'dev_1',
    serial: 'S1',
    online: true,
    lease_session: 'up-1',
    lease_expires_at: '2026-01-01T00:00:00Z',
    heartbeat_rtt_ms: { p50: 1, p95: 2, max: 3 },
    last_error: '',
  },
  policy: {
    backend: 'platform',
    checkpoint: 'cp',
    requests: 1,
    retries: 0,
    failures: 0,
    rtt_p50_ms: 1,
    rtt_p95_ms: 2,
    rtt_max_ms: 3,
    deadline_miss_pct: 0,
  },
  cameras: ['overhead'],
}

function makeClient(socket: FakeSocket, extra: Partial<ConstructorParameters<typeof StationClient>[0]> = {}) {
  const logs = new LogStore(10)
  const client = new StationClient({
    wsUrl: 'ws://test/ws',
    createSocket: () => socket,
    autoReconnect: false,
    logStore: logs,
    ...extra,
  })
  return { client, logs }
}

describe('StationClient', () => {
  it('connects, sends connect frame, and applies hello/state/log frames', () => {
    const socket = new FakeSocket()
    const { client, logs } = makeClient(socket)
    client.connect()
    expect(client.getView().connected).toBe(false)
    socket.open()
    expect(client.getView().connected).toBe(true)
    expect(socket.sent.map((s) => JSON.parse(s))).toEqual([{ t: 'connect' }])

    socket.emit({ t: 'hello', protocol: 1, version: '0.1.0', capabilities: ['state'], topics: ['state'] })
    expect(client.getView().hello?.protocol).toBe(1)

    socket.emit(snapshot)
    expect(client.getView().snapshot?.station.state).toBe('running')
    expect(client.getView().snapshot?.platform.serial).toBe('S1')

    socket.emit({ t: 'log', seq: 1, ts: 1, level: 'info', category: 'station', message: 'hello' })
    expect(logs.getEntries()).toHaveLength(1)
    expect(logs.getEntries()[0].message).toBe('hello')

    socket.emit({ t: 'error', code: 'command_rejected', message: 'dry-run' })
    expect(client.getView().lastError).toBe('dry-run')

    socket.emit({ t: 'ack', ok: true, action: 'start', state: 'running' })
    expect(client.getView().lastError).toBe('dry-run')
  })

  it('sends control and subscribe frames and reports disconnected sends', () => {
    const socket = new FakeSocket()
    const { client } = makeClient(socket)
    expect(client.command('start')).toBe(false)
    expect(client.getView().lastError).toContain('not connected')
    client.connect()
    socket.open()
    expect(client.command('estop')).toBe(true)
    expect(client.subscribeTopics(['log'])).toBe(true)
    expect(socket.sent.map((s) => JSON.parse(s))).toContainEqual({ t: 'control', action: 'estop' })
    expect(socket.sent.map((s) => JSON.parse(s))).toContainEqual({ t: 'subscribe', topics: ['log'] })
  })

  it('handles close and reconnects with backoff when enabled', () => {
    vi.useFakeTimers()
    const sockets: FakeSocket[] = []
    const logs = new LogStore(10)
    const client = new StationClient({
      wsUrl: 'ws://test/ws',
      createSocket: () => {
        const s = new FakeSocket()
        sockets.push(s)
        return s
      },
      autoReconnect: true,
      reconnectMinMs: 100,
      reconnectMaxMs: 400,
      logStore: logs,
    })
    client.connect()
    sockets[0].open()
    sockets[0].drop()
    expect(client.getView().connected).toBe(false)
    vi.advanceTimersByTime(99)
    expect(sockets).toHaveLength(1)
    vi.advanceTimersByTime(1)
    expect(sockets).toHaveLength(2)
    sockets[1].drop()
    vi.advanceTimersByTime(100)
    expect(sockets).toHaveLength(2)
    vi.advanceTimersByTime(100)
    expect(sockets).toHaveLength(3)
    client.disconnect()
    expect(client.getView().connected).toBe(false)
    sockets[2].drop()
    vi.advanceTimersByTime(1000)
    expect(sockets).toHaveLength(3)
    vi.useRealTimers()
  })

  it('calls current-device and bind-device endpoints', async () => {
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, _init?: RequestInit) => {
      if (String(url) === '/api/devices/current') {
        return new Response(JSON.stringify({ configured: { id: 'dev_1' }, consistent: true, warnings: [] }), { status: 200 })
      }
      return new Response(JSON.stringify({ ok: true, device: { id: 'dev_2' } }), { status: 200 })
    })
    const client = new StationClient({
      createSocket: () => new FakeSocket(),
      fetchImpl: fetchImpl as unknown as typeof fetch,
      autoReconnect: false,
    })
    const current = await client.currentDevice()
    expect(current.consistent).toBe(true)
    expect(String(fetchImpl.mock.calls[0][0])).toBe('/api/devices/current')
    const bound = await client.bindDevice('dev_2')
    expect(bound.device.id).toBe('dev_2')
    const bindCall = fetchImpl.mock.calls[1]
    expect(bindCall[1]?.method).toBe('POST')
    expect(JSON.parse(String(bindCall[1]?.body))).toEqual({ device_id: 'dev_2' })
  })

  it('parses HTTP errors and posts JSON bodies', async () => {
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      const body = init?.body ? JSON.parse(String(init.body)) : {}
      if (String(url) === '/api/control' && body.action === 'start') {
        return new Response(JSON.stringify({ ok: true, action: 'start', state: 'running', message: 'started' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      return new Response(JSON.stringify({ detail: { code: 'invalid_command', message: 'bad action' } }), { status: 400 })
    })
    const client = new StationClient({ createSocket: () => new FakeSocket(), fetchImpl: fetchImpl as unknown as typeof fetch, autoReconnect: false })
    const res = await client.control('start')
    expect(res.ok).toBe(true)
    const call = fetchImpl.mock.calls[0]
    expect(call[1]?.method).toBe('POST')
    expect(JSON.parse(String(call[1]?.body))).toEqual({ action: 'start' })
    await expect(client.control('nope')).rejects.toThrow('bad action')
  })
})
