import { describe, expect, it, vi, beforeEach } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import '@/i18n'
import { JointBar } from './JointBar'
import { ControlBar } from './ControlBar'
import { stationClient } from '@/lib/stationClient'

vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

describe('JointBar', () => {
  it('renders joint label and numeric values', () => {
    render(<JointBar index={0} q={0.12} dq={-0.5} target={0.2} low={-0.1} high={0.3} />)
    expect(screen.getByTestId('joint-1')).toBeTruthy()
    expect(screen.getByText('0.120')).toBeTruthy()
    expect(screen.getByText('-0.500')).toBeTruthy()
    expect(screen.getByText('0.200')).toBeTruthy()
  })
})

describe('ControlBar', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('sends estop immediately without confirmation', async () => {
    const spy = vi.spyOn(stationClient, 'control').mockResolvedValue({ ok: true, action: 'estop', state: 'safe_stop', message: 'estop' })
    render(<ControlBar dryRun={false} connected={true} />)
    fireEvent.click(screen.getByTestId('btn-estop'))
    await waitFor(() => expect(spy).toHaveBeenCalledWith('estop'))
  })

  it('disables motion buttons in dry-run but keeps estop enabled', async () => {
    const spy = vi.spyOn(stationClient, 'control').mockResolvedValue({ ok: true, action: 'estop', state: 'safe_stop', message: 'estop' })
    render(<ControlBar dryRun={true} connected={true} />)
    expect((screen.getByTestId('btn-estop') as HTMLButtonElement).disabled).toBe(false)
    const start = screen.getByRole('button', { name: /开始|Start/ }) as HTMLButtonElement
    expect(start.disabled).toBe(true)
    fireEvent.click(screen.getByTestId('btn-estop'))
    await waitFor(() => expect(spy).toHaveBeenCalledWith('estop'))
  })

  it('requires confirmation before home', async () => {
    const spy = vi.spyOn(stationClient, 'control').mockResolvedValue({ ok: true, action: 'home', state: 'idle', message: 'home' })
    render(<ControlBar dryRun={false} connected={true} />)
    const home = screen.getByRole('button', { name: /回零|Home/ })
    fireEvent.click(home)
    expect(spy).not.toHaveBeenCalled()
    const confirm = await screen.findByRole('button', { name: /确认|Confirm/ })
    fireEvent.click(confirm)
    await waitFor(() => expect(spy).toHaveBeenCalledWith('home'))
  })

  it('shows the arm-offline error when start is refused', async () => {
    const { toast } = await import('sonner')
    vi.spyOn(stationClient, 'control').mockResolvedValue({
      ok: false,
      action: 'start',
      state: 'idle',
      message: '机械臂未连接/未使能 (arm not ready): serial port missing',
    })
    render(<ControlBar dryRun={false} connected={true} />)
    fireEvent.click(screen.getByRole('button', { name: /开始|Start/ }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('机械臂未连接')))
  })
})
