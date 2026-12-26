import { useTranslation } from 'react-i18next'
import {
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from 'chart.js'
import { Line } from 'react-chartjs-2'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import type { StationSnapshot } from '@/lib/types'

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Filler, Tooltip, Legend)

export interface RttPoint {
  t: number
  policy: number
  heartbeat: number
}

interface Props {
  snapshot: StationSnapshot
  history: RttPoint[]
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg bg-muted px-3 py-2">
      <div className="text-[0.7rem] text-muted-foreground">{label}</div>
      <div className="mono mt-0.5 text-sm font-semibold text-foreground">{value}</div>
    </div>
  )
}

export function MetricsPanel({ snapshot, history }: Props) {
  const { t } = useTranslation()
  const { policy, platform, station } = snapshot
  const data = {
    labels: history.map((p) => p.t.toFixed(1)),
    datasets: [
      {
        label: t('control.policySeries'),
        data: history.map((p) => p.policy),
        borderColor: '#2563eb',
        backgroundColor: 'rgba(37, 99, 235, 0.12)',
        fill: true,
        tension: 0.25,
        pointRadius: 0,
        borderWidth: 1.5,
      },
      {
        label: t('control.heartbeatSeries'),
        data: history.map((p) => p.heartbeat),
        borderColor: '#137a44',
        backgroundColor: 'rgba(19, 122, 68, 0.10)',
        fill: true,
        tension: 0.25,
        pointRadius: 0,
        borderWidth: 1.5,
      },
    ],
  }
  const options = {
    responsive: true,
    maintainAspectRatio: false,
    animation: false as const,
    plugins: { legend: { display: true, labels: { boxWidth: 10, font: { size: 10 } } } },
    scales: {
      x: { display: false },
      y: { beginAtZero: true, ticks: { font: { size: 10 } } },
    },
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t('control.metrics')}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
          <Metric label={t('control.rttP50')} value={`${policy.rtt_p50_ms.toFixed(2)} ms`} />
          <Metric label={t('control.rttP95')} value={`${policy.rtt_p95_ms.toFixed(2)} ms`} />
          <Metric label={t('control.rttMax')} value={`${policy.rtt_max_ms.toFixed(2)} ms`} />
          <Metric label={t('control.deadlineMiss')} value={`${policy.deadline_miss_pct.toFixed(1)}%`} />
          <Metric label={t('control.requests')} value={policy.requests} />
          <Metric label={t('control.retries')} value={policy.retries} />
          <Metric label={t('control.failures')} value={policy.failures} />
          <Metric label={t('control.policyErrors')} value={station.policy_errors} />
          <Metric label={t('control.ticks')} value={station.ticks} />
          <Metric label={t('control.droppedFrames')} value={station.dropped_frames} />
          <Metric label={t('control.heartbeatRtt')} value={`${platform.heartbeat_rtt_ms.p50.toFixed(1)} / ${platform.heartbeat_rtt_ms.p95.toFixed(1)} / ${platform.heartbeat_rtt_ms.max.toFixed(1)} ms`} />
          <Metric label={t('control.policyBackend')} value={policy.backend} />
        </div>
        <div className="h-40">
          <Line data={data} options={options} aria-label={t('control.rttChartTitle')} />
        </div>
      </CardContent>
    </Card>
  )
}
