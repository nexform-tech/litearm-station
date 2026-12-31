import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Camera } from 'lucide-react'
import { cn } from '@/lib/utils'

interface Props {
  cameras: string[]
}

export function CameraView({ cameras }: Props) {
  const { t } = useTranslation()
  const [selected, setSelected] = useState<string>(cameras[0] ?? '')
  const [error, setError] = useState(false)

  useEffect(() => {
    if (!cameras.includes(selected)) setSelected(cameras[0] ?? '')
  }, [cameras, selected])

  useEffect(() => {
    setError(false)
  }, [selected])

  const showStream = Boolean(selected) && !error

  return (
    <div
      className="flex h-[26rem] min-w-0 flex-col overflow-hidden rounded-lg border border-border bg-background"
      data-testid="camera-view"
    >
      <div className="flex flex-none items-center justify-between gap-2 border-b border-border px-3 py-2">
        <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
          <Camera className="size-4" />
          {t('assistant.camera')}
        </div>
        {cameras.length > 1 && (
          <div className="flex flex-wrap justify-end gap-1">
            {cameras.map((name) => (
              <button
                key={name}
                type="button"
                onClick={() => setSelected(name)}
                className={cn(
                  'rounded-md border px-2 py-0.5 text-xs',
                  selected === name
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                    : 'border-border text-muted-foreground hover:bg-muted',
                )}
              >
                {name}
              </button>
            ))}
          </div>
        )}
      </div>
      <div
        className={cn(
          'flex min-h-0 flex-1 items-center justify-center overflow-hidden',
          showStream ? 'bg-black' : 'bg-muted',
        )}
      >
        {!selected ? (
          <div className="px-4 text-center text-xs text-muted-foreground">{t('assistant.cameraEmpty')}</div>
        ) : error ? (
          <div className="px-4 text-center text-xs text-[var(--danger)]">{t('assistant.cameraError')}</div>
        ) : (
          <img
            key={selected}
            src={`/api/camera/${encodeURIComponent(selected)}/mjpeg`}
            alt={`${t('assistant.camera')} ${selected}`}
            className="h-full w-full object-contain"
            onError={() => setError(true)}
          />
        )}
      </div>
    </div>
  )
}
