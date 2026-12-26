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

  it('sends estop immediately without confirmation', () => {
    const spy = vi.spyOn(stationClient, 'command').mockReturnValue(true)
    render(<ControlBar dryRun={false} connected={true} />)
    fireEvent.click(screen.getByTestId('btn-estop'))
    expect(spy).toHaveBeenCalledWith('estop')
  })

  it('disables motion buttons in dry-run but keeps estop enabled', () => {
    const spy = vi.spyOn(stationClient, 'command').mockReturnValue(true)
    render(<ControlBar dryRun={true} connected={true} />)
    expect((screen.getByTestId('btn-estop') as HTMLButtonElement).disabled).toBe(false)
    const start = screen.getByRole('button', { name: /开始|Start/ }) as HTMLButtonElement
    expect(start.disabled).toBe(true)
    fireEvent.click(screen.getByTestId('btn-estop'))
    expect(spy).toHaveBeenCalledWith('estop')
  })

  it('requires confirmation before home', async () => {
    const spy = vi.spyOn(stationClient, 'command').mockReturnValue(true)
    render(<ControlBar dryRun={false} connected={true} />)
    const home = screen.getByRole('button', { name: /回零|Home/ })
    fireEvent.click(home)
    expect(spy).not.toHaveBeenCalled()
    const confirm = await screen.findByRole('button', { name: /确认|Confirm/ })
    fireEvent.click(confirm)
    await waitFor(() => expect(spy).toHaveBeenCalledWith('home'))
  })
})
