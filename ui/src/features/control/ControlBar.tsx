import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { OctagonX, Play, Square, House, RotateCcw } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { stationClient } from '@/lib/stationClient'
import { abortActiveAssistantChat } from '@/features/assistant/useAssistantChat'

interface Props {
  dryRun: boolean
  connected: boolean
}

export function ControlBar({ dryRun, connected }: Props) {
  const { t } = useTranslation()
  const [confirm, setConfirm] = useState<'home' | 'reset' | null>(null)

  const send = async (action: string) => {
    if (action === 'estop') abortActiveAssistantChat()
    try {
      const res = await stationClient.control(action)
      if (res.ok) toast.success(`${t('control.commandSent')}: ${action}`)
      else toast.error(res.message || stationClient.getView().lastError || t('control.commandFailed'))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : t('control.commandFailed'))
    }
  }

  const motionDisabled = dryRun || !connected

  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button
        variant="danger"
        size="lg"
        onClick={() => void send('estop')}
        title={t('control.estopHint')}
        data-testid="btn-estop"
      >
        <OctagonX className="size-5" />
        {t('control.estop')}
      </Button>
      <Button variant="success" onClick={() => void send('start')} disabled={motionDisabled} title={dryRun ? t('control.dryRunBlocked') : undefined}>
        <Play className="size-4" />
        {t('control.start')}
      </Button>
      <Button variant="secondary" onClick={() => void send('stop')} disabled={motionDisabled}>
        <Square className="size-4" />
        {t('control.stop')}
      </Button>
      <Button variant="outline" onClick={() => setConfirm('home')} disabled={motionDisabled}>
        <House className="size-4" />
        {t('control.home')}
      </Button>
      <Button variant="outline" onClick={() => setConfirm('reset')} disabled={motionDisabled}>
        <RotateCcw className="size-4" />
        {t('control.reset')}
      </Button>

      <Dialog open={confirm !== null} onOpenChange={(open) => !open && setConfirm(null)}>
        <DialogContent>
          <DialogTitle>{confirm === 'home' ? t('control.confirmHomeTitle') : t('control.confirmResetTitle')}</DialogTitle>
          <DialogDescription>{confirm === 'home' ? t('control.confirmHomeBody') : t('control.confirmResetBody')}</DialogDescription>
          <div className="mt-4 flex justify-end gap-2">
            <Button variant="outline" onClick={() => setConfirm(null)}>
              {t('common.cancel')}
            </Button>
            <Button
              variant="default"
              onClick={() => {
                if (confirm) void send(confirm)
                setConfirm(null)
              }}
            >
              {t('common.confirm')}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  )
}
