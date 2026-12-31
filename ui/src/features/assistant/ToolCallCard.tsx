import { useTranslation } from 'react-i18next'
import { Check, Wrench, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type { ToolCallInfo } from './assistantClient'

interface Props {
  call: ToolCallInfo
  onConfirm?: (callId: string, approved: boolean) => void
}

const STATUS_KEY: Record<ToolCallInfo['status'], string> = {
  running: 'assistant.toolRunning',
  done: 'assistant.toolDone',
  failed: 'assistant.toolFailed',
  awaiting_confirm: 'assistant.awaitingConfirm',
  rejected: 'assistant.toolRejected',
}

export function ToolCallCard({ call, onConfirm }: Props) {
  const { t } = useTranslation()
  const canConfirm = call.status === 'awaiting_confirm' && onConfirm !== undefined
  return (
    <div data-testid={`tool-call-${call.callId}`} className="rounded-lg border border-border bg-background px-2.5 py-1.5 text-xs">
      <div className="flex items-center gap-1.5">
        <Wrench className="size-3.5 flex-none text-muted-foreground" />
        <span className="font-medium text-foreground">
          {t('assistant.toolCall')}: {call.name}
        </span>
        <span
          className={cn(
            'ml-auto flex-none text-[0.65rem]',
            call.status === 'failed' || call.status === 'rejected'
              ? 'text-[var(--danger)]'
              : call.status === 'awaiting_confirm'
                ? 'text-[var(--warn)]'
                : 'text-muted-foreground',
          )}
        >
          {t(STATUS_KEY[call.status])}
        </span>
      </div>
      {call.description && call.status === 'awaiting_confirm' && (
        <div className="mt-1 break-words text-muted-foreground">{call.description}</div>
      )}
      {call.summary && <div className="mt-1 break-words text-muted-foreground">{call.summary}</div>}
      {canConfirm && (
        <div className="mt-1.5 flex justify-end gap-1.5">
          <Button
            size="sm"
            variant="outline"
            onClick={() => onConfirm?.(call.callId, false)}
            data-testid={`tool-reject-${call.callId}`}
          >
            <X className="size-3.5" />
            {t('common.cancel')}
          </Button>
          <Button size="sm" onClick={() => onConfirm?.(call.callId, true)} data-testid={`tool-confirm-${call.callId}`}>
            <Check className="size-3.5" />
            {t('common.confirm')}
          </Button>
        </div>
      )}
    </div>
  )
}
