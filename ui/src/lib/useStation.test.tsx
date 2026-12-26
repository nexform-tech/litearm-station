import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { logStore } from './logStore'
import { useLogs } from './useStation'

describe('useLogs', () => {
  it('subscribes to the log store and updates when entries are added', () => {
    logStore.clear()
    const { result } = renderHook(() => useLogs())
    expect(result.current).toEqual([])
    act(() => {
      logStore.add({ seq: 1, ts: 1, level: 'info', category: 'station', message: 'hello' })
    })
    expect(result.current).toHaveLength(1)
    expect(result.current[0].message).toBe('hello')
  })
})
