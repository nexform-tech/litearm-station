import { useState, type KeyboardEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Send, Square } from 'lucide-react'
import { Button } from '@/components/ui/button'

interface Props {
  disabled: boolean
  streaming: boolean
  onSend: (text: string) => void
  onStop: () => void
}

export function ChatInput({ disabled, streaming, onSend, onStop }: Props) {
  const { t } = useTranslation()
  const [text, setText] = useState('')

  const submit = () => {
    const value = text.trim()
    if (!value || disabled || streaming) return
    setText('')
    onSend(value)
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit()
    }
  }

  return (
    <div className="flex flex-none items-end gap-2 border-t border-border bg-background p-2">
      <textarea
        data-testid="assistant-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKeyDown}
        disabled={disabled}
        rows={1}
        placeholder={disabled ? t('assistant.notConfigured') : t('assistant.inputPlaceholder')}
        className="max-h-28 min-h-9 flex-1 resize-none rounded-lg border border-border bg-background px-3 py-2 text-sm text-foreground outline-none placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-[var(--accent)]/40 disabled:opacity-50"
      />
      {streaming ? (
        <Button
          type="button"
          variant="secondary"
          onClick={onStop}
          data-testid="assistant-stop"
          title={t('assistant.stop')}
          aria-label={t('assistant.stop')}
        >
          <Square className="size-4" />
        </Button>
      ) : (
        <Button
          type="button"
          onClick={submit}
          disabled={disabled || !text.trim()}
          data-testid="assistant-send"
          title={t('assistant.send')}
          aria-label={t('assistant.send')}
        >
          <Send className="size-4" />
        </Button>
      )}
    </div>
  )
}
