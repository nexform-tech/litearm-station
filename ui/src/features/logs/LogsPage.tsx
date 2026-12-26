import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ChevronDown, ChevronRight, Download, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { logStore } from '@/lib/logStore'
import { stationClient } from '@/lib/stationClient'
import { formatTime } from '@/lib/utils'
import { useLogs } from '@/lib/useStation'
import type { LogEntry } from '@/lib/types'

const LEVELS = ['debug', 'info', 'warn', 'error']

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err)
}

function hasFields(entry: LogEntry) {
  return Boolean(entry.fields && Object.keys(entry.fields).length > 0)
}

function levelTone(level: string): 'neutral' | 'ok' | 'warn' | 'danger' | 'info' {
  if (level === 'error') return 'danger'
  if (level === 'warn') return 'warn'
  if (level === 'info') return 'ok'
  return 'neutral'
}

export function LogsPage() {
  const { t } = useTranslation()
  const logs = useLogs()
  const [level, setLevel] = useState('')
  const [category, setCategory] = useState('')
  const [keyword, setKeyword] = useState('')
  const [expanded, setExpanded] = useState<Set<number>>(new Set())

  useEffect(() => {
    void (async () => {
      try {
        const res = await stationClient.getLogs({ limit: 500 })
        logStore.merge(res.entries ?? [])
      } catch (err) {
        toast.error(`${t('logs.loadFailed')}: ${errorText(err)}`)
      }
    })()
  }, [t])

  const categories = useMemo(() => [...new Set(logs.map((l) => l.category))].toSorted(), [logs])

  const filtered = useMemo(() => {
    const order: Record<string, number> = { debug: 0, info: 1, warn: 2, error: 3 }
    const minimum = level ? (order[level] ?? 0) : -1
    const needle = keyword.trim().toLowerCase()
    return logs.filter((entry) => {
      if (level && (order[entry.level] ?? 1) < minimum) return false
      if (category && entry.category !== category) return false
      if (needle) {
        const haystack = `${entry.message} ${JSON.stringify(entry.fields ?? {})}`.toLowerCase()
        if (!haystack.includes(needle)) return false
      }
      return true
    })
  }, [logs, level, category, keyword])

  const toggle = (seq: number) => {
    setExpanded((prev) => {
      const next = new Set(prev)
      if (next.has(seq)) next.delete(seq)
      else next.add(seq)
      return next
    })
  }

  const onExport = async (format: 'csv' | 'jsonl') => {
    try {
      const res = await stationClient.exportData({
        format,
        source: 'logs',
        level: level || undefined,
        category: category || undefined,
        q: keyword.trim() || undefined,
        limit: 10000,
      })
      toast.success(`${t('logs.exported')} ${res.path}`)
    } catch (err) {
      toast.error(`${t('logs.exportFailed')}: ${errorText(err)}`)
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-lg font-semibold">{t('logs.title')}</h1>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={() => void onExport('csv')}>
            <Download className="size-3.5" />
            {t('logs.exportCsv')}
          </Button>
          <Button variant="outline" size="sm" onClick={() => void onExport('jsonl')}>
            <Download className="size-3.5" />
            {t('logs.exportJsonl')}
          </Button>
          <Button variant="ghost" size="sm" onClick={() => logStore.clear()}>
            <Trash2 className="size-3.5" />
            {t('logs.clear')}
          </Button>
        </div>
      </div>

      <Card>
        <CardHeader className="flex-wrap">
          <CardTitle>{t('logs.live')}</CardTitle>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              aria-label={t('logs.filterLevel')}
              className="h-8 rounded-lg border border-border bg-background px-2 text-xs text-foreground"
              value={level}
              onChange={(e) => setLevel(e.target.value)}
            >
              <option value="">{t('logs.allLevels')}</option>
              {LEVELS.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
            <select
              aria-label={t('logs.filterCategory')}
              className="h-8 rounded-lg border border-border bg-background px-2 text-xs text-foreground"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            >
              <option value="">{t('logs.filterCategory')}</option>
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <Input
              aria-label={t('logs.filterKeyword')}
              placeholder={t('logs.filterKeyword')}
              value={keyword}
              onChange={(e) => setKeyword(e.target.value)}
              className="h-8 w-44 text-xs"
            />
            <span className="mono text-muted-foreground">
              {filtered.length}/{logs.length}
            </span>
          </div>
        </CardHeader>
        <CardContent className="max-h-[70vh] space-y-0.5 overflow-y-auto p-2">
          {filtered.length === 0 && <div className="p-3 text-xs text-muted-foreground">{t('logs.noLogs')}</div>}
          {filtered.map((entry) => {
            const expandable = hasFields(entry)
            const open = expanded.has(entry.seq)
            return (
              <div key={entry.seq} className="rounded-md px-2 py-1 text-xs hover:bg-muted">
                <div className="flex items-start gap-2">
                  <button
                    type="button"
                    className="mt-0.5 flex size-4 flex-none items-center justify-center text-muted-foreground disabled:opacity-30"
                    onClick={() => expandable && toggle(entry.seq)}
                    disabled={!expandable}
                    aria-label={t('logs.fields')}
                  >
                    {expandable ? open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" /> : null}
                  </button>
                  <span className="mono flex-none text-muted-foreground">{formatTime(entry.time ?? entry.ts)}</span>
                  <Badge tone={levelTone(entry.level)} className="flex-none text-[0.6rem] uppercase">
                    {entry.level}
                  </Badge>
                  <span className="mono flex-none text-muted-foreground">[{entry.category}]</span>
                  <span className="min-w-0 break-words">{entry.message}</span>
                </div>
                {open && expandable && (
                  <pre className="mono mt-1 ml-6 overflow-x-auto rounded bg-muted p-2 text-[0.65rem]">
                    {JSON.stringify(entry.fields, null, 2)}
                  </pre>
                )}
              </div>
            )
          })}
        </CardContent>
      </Card>
    </div>
  )
}
