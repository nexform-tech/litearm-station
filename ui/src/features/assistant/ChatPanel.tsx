import { AlertTriangle } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import type { AssistantMessage } from './assistantClient'
import type { AssistantStatus } from './useAssistantChat'
import { MessageList } from './MessageList'
import { ChatInput } from './ChatInput'

interface Props {
  messages: AssistantMessage[]
  welcome: string[]
  status: AssistantStatus
  configured: boolean
  error: string
  onSend: (text: string) => void
  onStop: () => void
  onConfirmTool?: (callId: string, approved: boolean) => void
}

export function ChatPanel({ messages, welcome, status, configured, error, onSend, onStop, onConfirmTool }: Props) {
  const { t } = useTranslation()
  const streaming = status === 'streaming' || status === 'awaiting_confirm'
  return (
    <div className="flex h-full flex-col" data-testid="assistant-chat">
      {!configured && (
        <div className="flex-none border-b border-border px-3 py-2 text-xs text-muted-foreground">
          {t('assistant.notConfigured')}
        </div>
      )}
      <MessageList messages={messages} welcome={welcome} streaming={streaming} onConfirmTool={onConfirmTool} />
      {error && (
        <div
          className="mx-3 mb-2 flex flex-none items-center gap-1.5 rounded-lg bg-[var(--danger-soft)] px-2.5 py-1.5 text-xs text-[var(--danger)]"
          role="alert"
        >
          <AlertTriangle className="size-3.5 flex-none" />
          <span className="min-w-0 break-words">{error}</span>
        </div>
      )}
      <ChatInput disabled={!configured} streaming={streaming} onSend={onSend} onStop={onStop} />
    </div>
  )
}
