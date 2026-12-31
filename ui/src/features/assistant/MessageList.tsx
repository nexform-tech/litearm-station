import { useTranslation } from 'react-i18next'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeSanitize from 'rehype-sanitize'
import type { AssistantMessage } from './assistantClient'
import { ToolCallCard } from './ToolCallCard'

interface Props {
  messages: AssistantMessage[]
  welcome: string[]
  streaming: boolean
  onConfirmTool?: (callId: string, approved: boolean) => void
}

export function MessageList({ messages, welcome, streaming, onConfirmTool }: Props) {
  const { t } = useTranslation()
  return (
    <div className="flex-1 space-y-3 overflow-y-auto p-3" data-testid="assistant-messages">
      {messages.length === 0 && welcome.length > 0 && (
        <div className="space-y-2" data-testid="assistant-welcome">
          {welcome.map((line, index) => (
            <div key={index} className="mr-auto max-w-[92%] rounded-xl bg-muted px-3 py-2 text-sm text-foreground">
              {line}
            </div>
          ))}
        </div>
      )}
      {messages.map((message) => {
        const isUser = message.role === 'user'
        const isTyping = !isUser && message.content === '' && streaming
        return (
          <div
            key={message.id}
            data-testid={`msg-${message.role}`}
            className={
              isUser
                ? 'ml-auto max-w-[85%] rounded-xl bg-primary px-3 py-2 text-sm break-words whitespace-pre-wrap text-primary-foreground'
                : 'mr-auto max-w-[92%] rounded-xl bg-muted px-3 py-2 text-sm break-words text-foreground'
            }
          >
            {!isUser && message.toolCalls && message.toolCalls.length > 0 && (
              <div className="mb-2 space-y-1.5">
                {message.toolCalls.map((call) => (
                  <ToolCallCard key={call.callId} call={call} onConfirm={onConfirmTool} />
                ))}
              </div>
            )}
            {isUser ? (
              message.content
            ) : isTyping ? (
              <span className="text-muted-foreground" data-testid="assistant-typing">
                {t('assistant.thinking')}
              </span>
            ) : (
              <div className="assistant-markdown">
                <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeSanitize]}>
                  {message.content}
                </ReactMarkdown>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
