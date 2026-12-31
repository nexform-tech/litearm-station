import { useTranslation } from 'react-i18next'
import { MessageSquare, Plus } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { CameraView } from '@/features/camera/CameraView'
import { ChatPanel } from './ChatPanel'
import { assistantClient, type AssistantClient } from './assistantClient'
import { useAssistantChat } from './useAssistantChat'

interface Props {
  cameras: string[]
  client?: AssistantClient
}

export function AssistantModule({ cameras, client = assistantClient }: Props) {
  const { t } = useTranslation()
  const chat = useAssistantChat(client)
  return (
    <Card data-testid="assistant-module">
      <CardHeader>
        <CardTitle className="flex items-center gap-1.5">
          <MessageSquare className="size-4" />
          {t('assistant.title')}
        </CardTitle>
        <Button variant="outline" size="sm" onClick={() => void chat.reset()} data-testid="assistant-new">
          <Plus className="size-3.5" />
          {t('assistant.newConversation')}
        </Button>
      </CardHeader>
      <CardContent className="grid gap-3 lg:grid-cols-[1.15fr_1fr]">
        <div className="h-[26rem] min-w-0 overflow-hidden rounded-lg border border-border bg-background">
          <ChatPanel
            messages={chat.messages}
            welcome={chat.welcome}
            status={chat.status}
            configured={chat.configured}
            error={chat.error}
            onSend={(text) => void chat.send(text)}
            onStop={chat.stop}
            onConfirmTool={(callId, approved) => void chat.confirmTool(callId, approved)}
          />
        </div>
        <CameraView cameras={cameras} />
      </CardContent>
    </Card>
  )
}
