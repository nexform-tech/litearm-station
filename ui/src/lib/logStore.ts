import type { LogEntry } from './types'

const DEFAULT_CAPACITY = 1000

export class LogStore {
  private entries: LogEntry[] = []
  private listeners = new Set<() => void>()
  private view: LogEntry[] = []
  private capacity: number
  private lastSeq = 0

  constructor(capacity = DEFAULT_CAPACITY) {
    this.capacity = capacity
  }

  add(entry: LogEntry): void {
    if (typeof entry.seq === 'number') {
      if (entry.seq <= this.lastSeq && this.entries.some((e) => e.seq === entry.seq)) return
      this.lastSeq = Math.max(this.lastSeq, entry.seq)
    }
    const next = [...this.entries, entry]
    this.entries = next.length > this.capacity ? next.slice(next.length - this.capacity) : next
    this.publish()
  }

  merge(entries: LogEntry[]): void {
    const bySeq = new Map<number, LogEntry>()
    for (const entry of [...this.entries, ...entries]) {
      const key = typeof entry.seq === 'number' ? entry.seq : Math.random()
      bySeq.set(key, entry)
    }
    const merged = [...bySeq.values()].toSorted((a, b) => (a.seq ?? 0) - (b.seq ?? 0))
    this.entries = merged.length > this.capacity ? merged.slice(merged.length - this.capacity) : merged
    for (const entry of merged) {
      if (typeof entry.seq === 'number') this.lastSeq = Math.max(this.lastSeq, entry.seq)
    }
    this.publish()
  }

  clear(): void {
    this.entries = []
    this.publish()
  }

  getEntries = (): LogEntry[] => this.view

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private publish(): void {
    this.view = this.entries.slice()
    for (const listener of this.listeners) listener()
  }
}

export const logStore = new LogStore()
