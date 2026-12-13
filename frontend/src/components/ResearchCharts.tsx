import type { BootstrapAggregateRow, TrainingEpochMetric } from '../types/api'

interface GroupedMetricDatum {
  label: string
  denseNetValue: number | null
  swinValue: number | null
}

export function GroupedComparisonChart({
  data,
  testId,
}: {
  data: GroupedMetricDatum[]
  testId?: string
}) {
  return (
    <div data-testid={testId} className="space-y-3">
      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
        <span className="inline-flex items-center gap-1.5 font-medium">
          <span className="h-3 w-3 rounded-sm bg-sky-700" /> DenseNet-121 (Epoch 4, 6.97M)
        </span>
        <span className="inline-flex items-center gap-1.5 font-medium">
          <span className="h-3 w-3 rounded-sm bg-indigo-600" /> Swin-Tiny (Epoch 8, 27.53M)
        </span>
      </div>

      <div className="space-y-3">
        {data.map((row) => {
          const densePct = row.denseNetValue !== null ? Math.min(100, row.denseNetValue * 100) : 0
          const swinPct = row.swinValue !== null ? Math.min(100, row.swinValue * 100) : 0
          return (
            <div key={row.label} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-800">{row.label}</span>
                <span className="font-mono text-slate-600">
                  DenseNet:{' '}
                  <strong className="text-sky-800">
                    {row.denseNetValue !== null ? row.denseNetValue.toFixed(4) : 'N/A'}
                  </strong>{' '}
                  · Swin:{' '}
                  <strong className="text-indigo-700">
                    {row.swinValue !== null ? row.swinValue.toFixed(4) : 'N/A'}
                  </strong>
                </span>
              </div>
              <div className="space-y-1">
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-sky-700 transition-all"
                    style={{ width: `${densePct}%` }}
                  />
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-indigo-600 transition-all"
                    style={{ width: `${swinPct}%` }}
                  />
                </div>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function BootstrapForestChart({
  rows,
  testId,
}: {
  rows: BootstrapAggregateRow[]
  testId?: string
}) {
  const minX = -0.02
  const maxX = 0.22
  const toPercent = (val: number) =>
    Math.min(100, Math.max(0, ((val - minX) / (maxX - minX)) * 100))
  const zeroPct = toPercent(0)

  return (
    <div data-testid={testId} className="space-y-4">
      {rows.map((row) => {
        const lowerPct = toPercent(row.delta_ci_95_lower)
        const upperPct = toPercent(row.delta_ci_95_upper)
        const pointPct = toPercent(row.observed_delta)

        return (
          <div
            key={row.metric}
            className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 space-y-2"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-bold text-slate-900">
                {row.metric} Difference (DenseNet-121 minus Swin-Tiny)
              </span>
              <span className="font-mono text-slate-700">
                Δ = <strong>+{row.observed_delta.toFixed(6)}</strong> · 95% CI [
                {row.delta_ci_95_lower.toFixed(6)}, {row.delta_ci_95_upper.toFixed(6)}] (
                {row.valid_replicates.toLocaleString()} replicates)
              </span>
            </div>

            <div className="relative h-8 w-full rounded bg-white border border-slate-200">
              <div
                title="Zero difference reference"
                className="absolute top-0 bottom-0 w-px border-l border-dashed border-slate-400"
                style={{ left: `${zeroPct}%` }}
              />
              <div
                className="absolute top-1/2 h-1 -translate-y-1/2 rounded bg-sky-600"
                style={{
                  left: `${lowerPct}%`,
                  width: `${Math.max(1, upperPct - lowerPct)}%`,
                }}
              />
              <div
                className="absolute top-1/2 h-3 w-0.5 -translate-y-1/2 bg-sky-800"
                style={{ left: `${lowerPct}%` }}
              />
              <div
                className="absolute top-1/2 h-3 w-0.5 -translate-y-1/2 bg-sky-800"
                style={{ left: `${upperPct}%` }}
              />
              <div
                title={`Observed Δ = +${row.observed_delta.toFixed(6)}`}
                className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rotate-45 rounded-xs border-2 border-white bg-sky-800 shadow"
                style={{ left: `${pointPct}%` }}
              />
            </div>

            <div className="flex justify-between font-mono text-[10px] text-slate-500">
              <span>{minX.toFixed(2)}</span>
              <span>0.00 (no difference)</span>
              <span>+0.10</span>
              <span>+{maxX.toFixed(2)}</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}

export function TrainingCurveChart({
  title,
  history,
  bestEpoch,
  accentColor = '#0369a1',
}: {
  title: string
  history: TrainingEpochMetric[]
  bestEpoch: number
  accentColor?: string
}) {
  if (history.length === 0) {
    return (
      <div className="rounded-lg border border-dashed border-slate-200 p-6 text-center text-xs text-slate-500">
        No epoch history recorded for {title}.
      </div>
    )
  }

  const width = 460
  const height = 190
  const padL = 42
  const padR = 16
  const padT = 18
  const padB = 28
  const plotW = width - padL - padR
  const plotH = height - padT - padB

  const allLosses = history.flatMap((h) => [h.train_loss, h.dev_loss])
  const minLoss = Math.min(...allLosses) * 0.96
  const maxLoss = Math.max(...allLosses) * 1.04
  const span = Math.max(0.01, maxLoss - minLoss)

  const xFor = (idx: number) =>
    history.length === 1 ? padL + plotW / 2 : padL + (idx / (history.length - 1)) * plotW
  const yFor = (val: number) => padT + ((maxLoss - val) / span) * plotH

  const trainPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'}${xFor(i).toFixed(1)},${yFor(h.train_loss).toFixed(1)}`)
    .join(' ')
  const devPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'}${xFor(i).toFixed(1)},${yFor(h.dev_loss).toFixed(1)}`)
    .join(' ')

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs font-bold text-slate-900">{title}</p>
        <div className="flex items-center gap-3 text-[11px] text-slate-600">
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-0.5 w-3 bg-slate-400" /> Train Loss
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-0.5 w-3" style={{ backgroundColor: accentColor }} />{' '}
            Dev Loss (Best Ep {bestEpoch})
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full overflow-visible"
        role="img"
        aria-label={title}
      >
        {[0, 0.5, 1].map((t) => {
          const y = padT + t * plotH
          const labelVal = maxLoss - t * span
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9" fill="#64748b">
                {labelVal.toFixed(2)}
              </text>
            </g>
          )
        })}

        <path d={trainPath} fill="none" stroke="#94a3b8" strokeWidth="2" strokeDasharray="4 3" />
        <path d={devPath} fill="none" stroke={accentColor} strokeWidth="2.5" />

        {history.map((h, i) => {
          const cx = xFor(i)
          const cy = yFor(h.dev_loss)
          const isBest = h.epoch === bestEpoch
          return (
            <g key={h.epoch}>
              <circle
                cx={cx}
                cy={cy}
                r={isBest ? 4.5 : 3}
                fill={isBest ? accentColor : '#ffffff'}
                stroke={accentColor}
                strokeWidth="2"
              />
              <text x={cx} y={height - 8} textAnchor="middle" fontSize="9" fill="#475569">
                E{h.epoch}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
