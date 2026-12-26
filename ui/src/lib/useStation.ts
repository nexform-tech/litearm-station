import { useSyncExternalStore } from 'react'
import { logStore } from './logStore'
import { stationClient } from './stationClient'
import type { LogEntry } from './types'

export function useStation() {
  return useSyncExternalStore(stationClient.subscribe, stationClient.getView, stationClient.getView)
}

export function useLogs(): LogEntry[] {
  return useSyncExternalStore(logStore.subscribe, logStore.getEntries, logStore.getEntries)
}
