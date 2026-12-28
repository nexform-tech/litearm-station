import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import '@/i18n'
import { TopBar } from './TopBar'

const view = {
  connected: true,
  hello: null,
  lastError: '',
  snapshot: {
    t: 'state' as const,
    ts: 1,
    station: {
      state: 'idle',
      reason: '',
      dry_run: false,
      driver: { mode: 'fake', name: 'fake', fault: null, read_only: false },
      q: [0, 0, 0, 0, 0, 0, 0],
      dq: [0, 0, 0, 0, 0, 0, 0],
      target: [0, 0, 0, 0, 0, 0, 0],
      limits: { span: [], low: [], high: [] },
      ticks: 0,
      dropped_frames: 0,
      policy_errors: 0,
    },
    platform: {
      device_id: 'dev_2',
      serial: 'LA4-B-002',
      name: 'Second Arm',
      model: 'LiteArm V4',
      online: true,
      lease_session: 's',
      lease_expires_at: '',
      heartbeat_rtt_ms: { p50: 0, p95: 0, max: 0 },
      last_error: '',
    },
    policy: {
      backend: 'platform',
      checkpoint: 'cp',
      requests: 0,
      retries: 0,
      failures: 0,
      rtt_p50_ms: 0,
      rtt_p95_ms: 0,
      rtt_max_ms: 0,
      deadline_miss_pct: 0,
    },
    cameras: [],
  },
}

vi.mock('@/lib/useStation', () => ({ useStation: () => view }))

describe('TopBar', () => {
  it('shows device name, serial and device id', () => {
    render(<TopBar />)
    expect(screen.getByText('Second Arm · LA4-B-002 · dev_2')).toBeTruthy()
  })
})
