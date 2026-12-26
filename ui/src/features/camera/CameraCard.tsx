import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Camera } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { cn } from '@/lib/utils'

interface Props {
  cameras: string[]
}

export function CameraCard({ cameras }: Props) {
  const { t } = useTranslation()
  const [selected, setSelected] = useState<string>(cameras[0] ?? '')
  const [error, setError] = useState(false)

  useEffect(() => {
    if (!cameras.includes(selected)) setSelected(cameras[0] ?? '')
  }, [cameras, selected])

  useEffect(() => {
    setError(false)
  }, [selected])

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-1.5">
          <Camera className="size-4" />
          {t('control.camera')}
        </CardTitle>
        {cameras.length > 1 && (
          <div className="flex gap-1">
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
      </CardHeader>
      <CardContent>
        {!selected ? (
          <div className="flex h-36 items-center justify-center rounded-lg bg-muted text-xs text-muted-foreground">
            {t('control.cameraEmpty')}
          </div>
        ) : error ? (
          <div className="flex h-36 items-center justify-center rounded-lg bg-muted text-xs text-[var(--danger)]">
            {t('control.cameraError')}
          </div>
        ) : (
          <img
            key={selected}
            src={`/api/camera/${encodeURIComponent(selected)}/mjpeg`}
            alt={`${t('control.camera')} ${selected}`}
            className="max-h-64 w-full rounded-lg bg-black object-contain"
            onError={() => setError(true)}
          />
        )}
      </CardContent>
    </Card>
  )
}
