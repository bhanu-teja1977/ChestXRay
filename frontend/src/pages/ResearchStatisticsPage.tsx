import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle,
  BarChart3,
  BookOpen,
  Database,
  FileSpreadsheet,
  GitCompare,
  ShieldAlert,
} from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { AuthenticatedImage } from '../components/AuthenticatedImage'
import { BootstrapForestChart, TrainingCurveChart } from '../components/ResearchCharts'
import { PageSkeleton } from '../components/Skeleton'
import type { ResearchSummary } from '../types/api'

export function ResearchStatisticsPage() {
  const [data, setData] = useState<ResearchSummary | null>(null)
  const [imbalanceSplit, setImbalanceSplit] = useState<'train' | 'dev' | 'official_valid'>('train')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    apiClient
      .getResearchSummary()
      .then((res) => {
        if (active) setData(res)
      })
      .catch((err) => {
        if (active) {
          setError(
            err instanceof ApiError
              ? err.message
              : 'Unable to load verified research statistics.',
          )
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
    return <PageSkeleton cards={4} />
  }

  if (error || !data) {
    return (
      <div
        role="alert"
        className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800"
      >
        {error || 'Research statistics are unavailable.'}
      </div>
    )
  }

  const c = data.dataset_counts
  const dense = data.models.find((m) => m.architecture === 'densenet121')
  const swin = data.models.find((m) => m.architecture === 'swin_t')
  const splitRows = data.class_imbalance.filter((row) => row.split === imbalanceSplit)
  const aurocBootstrapRows = data.bootstrap.per_disease_results.filter((r) => r.metric === 'AUROC')

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-900">
            <FileSpreadsheet className="h-6 w-6 text-sky-700" />
            Research Methodology, Dataset & Statistics
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Verified CheXpert-v1.0-small cohort partitioning, class imbalance, training dynamics,
            and paired bootstrap uncertainty analysis.
          </p>
        </div>
        <Link
          to="/models/comparison"
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          <GitCompare className="h-4 w-4 text-sky-700" />
          Open Model Comparison
        </Link>
      </div>

      {/* Dataset Cohort KPIs */}
      <section data-testid="dataset-stats-section" className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500">
            <span>Training Split</span>
            <Database className="h-4 w-4 text-sky-600" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {c.training_records.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {c.unique_patients_train_split.toLocaleString()} unique patients (frontal only)
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500">
            <span>Development Split</span>
            <Database className="h-4 w-4 text-indigo-600" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {c.development_records.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {c.unique_patients_dev_split.toLocaleString()} patients · {c.patient_overlap_train_dev}{' '}
            train/dev overlap
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500">
            <span>Official Validation</span>
            <Database className="h-4 w-4 text-emerald-600" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {c.official_validation_records.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {c.unique_patients_official_valid.toLocaleString()} unique patients (held-out)
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase text-slate-500">
            <span>Filtered Lateral Studies</span>
            <Database className="h-4 w-4 text-slate-500" />
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {c.lateral_records.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Excluded from {c.total_records.toLocaleString()} total CSV records
          </p>
        </div>
      </section>

      {/* Class Imbalance & Prevalence Shift */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="flex items-center gap-2 text-lg font-bold text-slate-900">
              <BarChart3 className="h-5 w-5 text-sky-700" />
              Class Imbalance & Distribution Shift ({imbalanceSplit})
            </h2>
            <p className="text-xs text-slate-500">
              Positive prevalence computed over known (`0` / `1`) observations, excluding `-1`
              uncertain entries under `U-Ignore`.
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1 text-xs font-semibold">
            {(['train', 'dev', 'official_valid'] as const).map((split) => (
              <button
                key={split}
                type="button"
                onClick={() => setImbalanceSplit(split)}
                className={`rounded-md px-3 py-1 transition ${
                  imbalanceSplit === split
                    ? 'bg-white text-sky-800 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {split === 'train'
                  ? 'Train (152,895)'
                  : split === 'dev'
                    ? 'Dev (38,132)'
                    : 'Official Valid (202)'}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-x-8 gap-y-2.5 md:grid-cols-2" data-testid="class-imbalance-chart">
          {splitRows.map((row) => {
            const pct = row.positive_prevalence_over_known * 100
            return (
              <div key={row.disease_label} className="space-y-1 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-slate-800">{row.disease_label}</span>
                  <span className="font-mono text-[11px] text-slate-600">
                    {pct.toFixed(2)}% ({row.positive.toLocaleString()} pos ·{' '}
                    {row.uncertain.toLocaleString()} unc)
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="h-full rounded-full bg-sky-700"
                    style={{ width: `${Math.max(pct > 0 ? 2 : 0, Math.min(100, pct))}%` }}
                  />
                </div>
              </div>
            )
          })}
        </div>
      </section>

      {/* Training History Curves & Paired Bootstrap */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {dense && (
          <TrainingCurveChart
            title="DenseNet-121 Training vs Development Loss (Epochs 1–4)"
            history={dense.training_history}
            bestEpoch={dense.best_epoch}
            accentColor="#0369a1"
          />
        )}
        {swin && (
          <TrainingCurveChart
            title="Swin-Tiny Training vs Development Loss (Epochs 1–8)"
            history={swin.training_history}
            bestEpoch={swin.best_epoch}
            accentColor="#4f46e5"
          />
        )}
      </div>

      {/* Bootstrap Confidence Intervals + Per-disease Deltas */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div>
          <h2 className="text-lg font-bold text-slate-900">
            5,000-Replicate Paired Patient-Level Bootstrap Summary
          </h2>
          <p className="text-xs text-slate-600">
            Aggregate and per-disease observed deltas (DenseNet-121 minus Swin-Tiny) with 95%
            confidence intervals on the 202-image (200-patient) official validation cohort.
          </p>
        </div>

        <BootstrapForestChart rows={data.bootstrap.aggregate_results} />

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-3">Disease (AUROC Delta)</th>
                <th className="py-2 pr-3">DenseNet</th>
                <th className="py-2 pr-3">Swin</th>
                <th className="py-2 pr-3">Observed Δ</th>
                <th className="py-2 pr-3">95% CI</th>
                <th className="py-2">Valid Replicates</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {aurocBootstrapRows.map((row) => (
                <tr key={row.disease_label}>
                  <td className="py-2 pr-3 font-medium text-slate-900">{row.disease_label}</td>
                  <td className="py-2 pr-3 font-mono">
                    {row.densenet_observed !== null ? row.densenet_observed.toFixed(4) : 'N/A'}
                  </td>
                  <td className="py-2 pr-3 font-mono">
                    {row.swin_observed !== null ? row.swin_observed.toFixed(4) : 'N/A'}
                  </td>
                  <td className="py-2 pr-3 font-mono font-semibold">
                    {row.observed_delta !== null
                      ? `${row.observed_delta >= 0 ? '+' : ''}${row.observed_delta.toFixed(4)}`
                      : 'N/A'}
                  </td>
                  <td className="py-2 pr-3 font-mono text-slate-600">
                    {row.delta_ci_95_lower !== null && row.delta_ci_95_upper !== null
                      ? `[${row.delta_ci_95_lower.toFixed(4)}, ${row.delta_ci_95_upper.toFixed(4)}]`
                      : 'N/A'}
                  </td>
                  <td className="py-2 font-mono text-slate-500">
                    {row.valid_replicates.toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Verified Evaluation Plot Gallery */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div>
          <h2 className="text-lg font-bold text-slate-900">Verified Evaluation Figures</h2>
          <p className="text-xs text-slate-500">
            Streamed securely via authenticated allowlisted plot endpoints directly from saved
            evaluation PNGs.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-2" data-testid="research-plots-gallery">
          {data.plots
            .filter((p) => p.available)
            .map((plot) => (
              <div
                key={plot.key}
                className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50/50 p-4"
              >
                <p className="text-sm font-semibold text-slate-900">{plot.title}</p>
                <p className="mt-0.5 text-xs text-slate-600">{plot.description}</p>
                <AuthenticatedImage
                  src={plot.image_url}
                  alt={plot.title}
                  testId={`research-plot-${plot.key}`}
                  className="mt-3 max-h-80 w-full rounded-lg border border-slate-200 bg-white object-contain"
                />
              </div>
            ))}
        </div>
      </section>

      {/* Limitations & Manuscript Status */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-xl border border-amber-200 bg-amber-50/70 p-6 text-xs text-amber-950">
          <h2 className="flex items-center gap-2 text-sm font-bold">
            <AlertTriangle className="h-4 w-4 text-amber-700" />
            Research Limitations & Clinical Safety
          </h2>
          <ul className="mt-3 list-disc space-y-1.5 pl-4">
            {data.limitations.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
          <p className="mt-3 flex items-start gap-1.5 border-t border-amber-200 pt-3 font-medium">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" />
            <span>{data.clinical_disclaimer}</span>
          </p>
        </section>

        <section
          data-testid="manuscript-section"
          className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
        >
          <div>
            <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900">
              <BookOpen className="h-4 w-4 text-sky-700" />
              IEEE Research Manuscript
            </h2>
            <p className="mt-2 text-sm font-semibold text-slate-800">{data.manuscript.title}</p>
            <span className="mt-2 inline-block rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">
              {data.manuscript.status}
            </span>
            <p className="mt-3 text-xs text-slate-600">{data.manuscript.notes}</p>
          </div>
          {data.manuscript.available && data.manuscript.url ? (
            <a
              href={data.manuscript.url}
              target="_blank"
              rel="noreferrer"
              className="mt-4 inline-flex w-fit items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-800"
            >
              Open Approved Manuscript
            </a>
          ) : (
            <p className="mt-4 rounded-lg border border-dashed border-slate-300 bg-slate-50 p-3 text-xs text-slate-500">
              No manuscript file is attached yet; a verified publication link can be registered once
              finalized.
            </p>
          )}
        </section>
      </div>
    </div>
  )
}
