import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, Cpu, GitCompare, ShieldAlert } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { PageSkeleton } from '../components/Skeleton'
import type { ModelStatus, ResearchSummary } from '../types/api'

export function ModelInfoPage() {
  const [statuses, setStatuses] = useState<{
    primary_model: ModelStatus
    comparison_model: ModelStatus
  } | null>(null)
  const [research, setResearch] = useState<ResearchSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    Promise.all([
      apiClient.getModelsStatus(),
      apiClient.getResearchSummary().catch(() => null),
    ])
      .then(([statusData, researchData]) => {
        if (!active) return
        setStatuses(statusData)
        setResearch(researchData)
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof ApiError ? err.message : 'Unable to fetch model status.')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  if (loading) {
    return <PageSkeleton cards={2} />
  }

  if (error || !statuses) {
    return (
      <div
        role="alert"
        className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800"
      >
        {error || 'Model status endpoint unavailable.'}
      </div>
    )
  }

  const models = [
    { role: 'Primary Inference Model', data: statuses.primary_model, layer: 'features.norm5_post_relu' },
    {
      role: 'Comparison Model',
      data: statuses.comparison_model,
      layer: 'backbone.features_norm_permuted',
    },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-900">
            <Cpu className="h-6 w-6 text-sky-700" />
            Model Registry & Runtime Status
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Live checkpoint readiness, architecture metadata, parameter counts, Grad-CAM target
            layers, and dev-calibrated per-label decision thresholds.
          </p>
        </div>

        <Link
          to="/models/comparison"
          className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-800"
        >
          <GitCompare className="h-4 w-4" />
          Open Benchmark Comparison
        </Link>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {models.map(({ role, data, layer }) => {
          const researchMatch = research?.models.find((m) => m.architecture === data.architecture)
          return (
            <section
              key={data.architecture}
              data-testid={`model-info-card-${data.architecture}`}
              className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
            >
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    {role}
                  </p>
                  <h2 className="mt-0.5 text-lg font-bold text-slate-900">{data.model_name}</h2>
                  <p className="text-xs text-slate-600">
                    Version: <code>{data.model_version}</code>
                  </p>
                </div>

                {data.is_trained ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-3 py-1 text-xs font-semibold text-emerald-800">
                    <CheckCircle2 className="h-3.5 w-3.5" /> Trained Ready
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-3 py-1 text-xs font-semibold text-amber-900">
                    <AlertTriangle className="h-3.5 w-3.5" /> {data.status_code}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-slate-500">Architecture</p>
                  <p className="mt-0.5 font-mono font-bold text-slate-900">{data.architecture}</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-slate-500">Parameters</p>
                  <p className="mt-0.5 font-mono font-bold text-slate-900">
                    {data.parameter_count ? data.parameter_count.toLocaleString() : '—'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-slate-500">Best Epoch</p>
                  <p className="mt-0.5 font-mono font-bold text-slate-900">
                    {data.best_epoch ?? researchMatch?.best_epoch ?? '—'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-slate-500">Dataset</p>
                  <p className="mt-0.5 font-semibold text-slate-900">
                    {data.training_dataset || 'CheXpert-v1.0-small'}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3 col-span-2">
                  <p className="text-slate-500">Grad-CAM Spatial Layer</p>
                  <p className="mt-0.5 font-mono text-[11px] font-semibold text-slate-900">
                    {layer}
                  </p>
                </div>
              </div>

              {researchMatch && (
                <div className="rounded-lg border border-sky-100 bg-sky-50/50 p-3 text-xs text-slate-700">
                  <p className="font-semibold text-sky-950">
                    Verified Official Validation (202 images):{' '}
                    <span className="font-mono">
                      AUROC{' '}
                      {researchMatch.official_valid_evaluation.overall.macro_roc_auc?.toFixed(4) ??
                        'N/A'}{' '}
                      · F1 {researchMatch.official_valid_evaluation.overall.macro_f1.toFixed(4)}
                    </span>
                  </p>
                  <p className="mt-1 font-mono text-[10px] text-slate-500 break-all">
                    SHA-256: {researchMatch.checkpoint_sha256}
                  </p>
                </div>
              )}

              <p className="text-xs text-slate-700">{data.message}</p>

              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Configured Per-Class Thresholds ({data.labels.length} CheXpert Labels)
                </h3>
                <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  {data.labels.map((label) => (
                    <div
                      key={label}
                      className="flex items-center justify-between rounded border border-slate-200 px-2.5 py-1 text-xs"
                    >
                      <span className="truncate text-slate-800">{label}</span>
                      <span className="font-mono font-semibold text-slate-700">
                        {(data.thresholds[label] ?? 0.5).toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          )
        })}
      </div>

      <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-950">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
        <span>
          Decision-support models reported here are research prototypes and have not received
          clinical validation or regulatory clearance. Qualified healthcare professional judgment is
          required for all clinical interpretations.
        </span>
      </div>
    </div>
  )
}
