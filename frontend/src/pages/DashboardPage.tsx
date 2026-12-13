import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ClipboardCheck,
  Cpu,
  FileText,
  FlaskConical,
  GitCompare,
  Image as ImageIcon,
  Plus,
  Upload,
  Users,
} from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { PageSkeleton } from '../components/Skeleton'
import { PredictionStatusBadge, ReviewStatusBadge } from '../components/StatusBadge'
import type { DashboardSummary, ResearchSummary } from '../types/api'

function formatParams(count?: number | null): string {
  if (!count) return '—'
  return `${(count / 1_000_000).toFixed(2)}M params`
}

export function DashboardPage() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null)
  const [research, setResearch] = useState<ResearchSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    Promise.all([
      apiClient.getDashboardSummary(),
      apiClient.getResearchSummary().catch(() => null),
    ])
      .then(([data, researchData]) => {
        if (!active) return
        setSummary(data)
        setResearch(researchData)
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof ApiError ? err.message : 'Failed to load dashboard data.')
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

  if (error || !summary) {
    return (
      <div
        role="alert"
        className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800"
      >
        {error || 'Dashboard summary unavailable.'}
      </div>
    )
  }

  const primary = summary.primary_model_status
  const comparison = summary.comparison_model_status
  const distribution = summary.disease_distribution || []
  const usage = summary.model_usage || []
  const completedCount = summary.completed_predictions ?? summary.total_predictions

  const maxPositive = Math.max(1, ...distribution.map((d) => d.positive_count))
  const usageByArch = Object.fromEntries(usage.map((u) => [u.architecture, u]))
  const denseResearch = research?.models.find((m) => m.architecture === 'densenet121')
  const swinResearch = research?.models.find((m) => m.architecture === 'swin_t')
  const denseOfficialAuroc = denseResearch?.official_valid_evaluation.overall.macro_roc_auc ?? null
  const swinOfficialAuroc = swinResearch?.official_valid_evaluation.overall.macro_roc_auc ?? null
  const aurocBootstrap = research?.bootstrap.aggregate_results.find((b) => b.metric === 'macro_auroc')

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Clinical Decision Support Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Live database analytics, multi-model inference readiness, recent predictions, and clinical
            review queues.
          </p>
        </div>
        <div className="flex flex-wrap gap-2.5">
          <Link
            to="/models/comparison"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <GitCompare className="h-4 w-4 text-sky-700" />
            Model Comparison
          </Link>
          <Link
            to="/patients/new"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <Plus className="h-4 w-4" />
            Register Patient
          </Link>
          <Link
            to="/upload"
            className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-sky-800"
          >
            <Upload className="h-4 w-4" />
            Upload Chest X-ray
          </Link>
        </div>
      </div>

      {/* Live Database KPI Metrics */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-xs font-semibold uppercase tracking-wide">Permitted Patients</span>
            <Users className="h-4 w-4 text-sky-600" />
          </div>
          <p data-testid="stat-total-patients" className="mt-2 text-3xl font-bold text-slate-900">
            {summary.total_patients}
          </p>
          <p className="mt-1 text-xs text-slate-500">Active clinical registry records</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-xs font-semibold uppercase tracking-wide">Analyzed Images</span>
            <ImageIcon className="h-4 w-4 text-indigo-600" />
          </div>
          <p data-testid="stat-analyzed-images" className="mt-2 text-3xl font-bold text-slate-900">
            {summary.total_analyzed_images}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {summary.total_xray_images} uploaded · {completedCount} completed runs
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-xs font-semibold uppercase tracking-wide">Pending Reports</span>
            <FileText className="h-4 w-4 text-amber-600" />
          </div>
          <p data-testid="stat-pending-reports" className="mt-2 text-3xl font-bold text-slate-900">
            {summary.pending_reports}
          </p>
          <p className="mt-1 text-xs text-slate-500">Awaiting clinician sign-off</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-xs font-semibold uppercase tracking-wide">Reviewed Reports</span>
            <ClipboardCheck className="h-4 w-4 text-emerald-600" />
          </div>
          <p data-testid="stat-reviewed-reports" className="mt-2 text-3xl font-bold text-slate-900">
            {summary.approved_reports + summary.rejected_reports}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {summary.approved_reports} approved · {summary.rejected_reports} rejected
          </p>
        </div>
      </div>

      {/* Model Readiness Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div
          data-testid="primary-model-card"
          className={`rounded-xl border p-5 shadow-sm ${
            !primary.inference_available
              ? 'border-rose-200 bg-rose-50/70'
              : primary.is_mock_or_test_mode
                ? 'border-amber-300 bg-amber-50/70'
                : 'border-emerald-200 bg-emerald-50/60'
          }`}
        >
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Cpu className="h-5 w-5 text-slate-800" />
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  Primary Model: {primary.model_name}
                </h2>
                <p className="text-xs text-slate-600">
                  Version: <code>{primary.model_version}</code> · Mode:{' '}
                  <code>{primary.runtime_mode}</code>
                </p>
              </div>
            </div>
            {primary.is_trained ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-1 text-xs font-semibold text-emerald-800">
                <CheckCircle2 className="h-3.5 w-3.5" /> Trained Ready
              </span>
            ) : primary.is_mock_or_test_mode ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-200 px-2.5 py-1 text-xs font-semibold text-amber-900">
                <AlertTriangle className="h-3.5 w-3.5" /> Integration Test Mode
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-rose-200 px-2.5 py-1 text-xs font-semibold text-rose-900">
                <AlertTriangle className="h-3.5 w-3.5" /> Inference Unavailable
              </span>
            )}
          </div>
          <p className="mt-3 text-xs text-slate-700">{primary.message}</p>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/70 pt-2.5 text-[11px] text-slate-600">
            <span>
              {formatParams(primary.parameter_count)}
              {primary.best_epoch ? ` · Best Epoch ${primary.best_epoch}` : ''}
              {usageByArch.densenet121
                ? ` · ${usageByArch.densenet121.prediction_count} live runs`
                : ' · 0 live runs'}
            </span>
            <Link to="/models/status" className="font-semibold text-sky-800 hover:underline">
              Inspect Status →
            </Link>
          </div>
        </div>

        <div
          data-testid="comparison-model-card"
          className={`rounded-xl border p-5 shadow-sm ${
            comparison.is_trained
              ? 'border-indigo-200 bg-indigo-50/40'
              : comparison.is_mock_or_test_mode
                ? 'border-amber-200 bg-amber-50/50'
                : 'border-slate-200 bg-white'
          }`}
        >
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Activity className="h-5 w-5 text-indigo-700" />
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  Comparison Model: {comparison.model_name}
                </h2>
                <p className="text-xs text-slate-600">
                  Version: <code>{comparison.model_version}</code>
                </p>
              </div>
            </div>
            <span
              className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
                comparison.is_trained
                  ? 'bg-indigo-100 text-indigo-800'
                  : comparison.is_mock_or_test_mode
                    ? 'bg-amber-200 text-amber-900'
                    : 'bg-slate-100 text-slate-700'
              }`}
            >
              {comparison.is_trained
                ? 'Trained Ready'
                : comparison.is_mock_or_test_mode
                  ? 'Test Mode'
                  : 'Unavailable'}
            </span>
          </div>
          <p className="mt-3 text-xs text-slate-700">{comparison.message}</p>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/70 pt-2.5 text-[11px] text-slate-600">
            <span>
              {formatParams(comparison.parameter_count)}
              {comparison.best_epoch ? ` · Best Epoch ${comparison.best_epoch}` : ''}
              {usageByArch.swin_t
                ? ` · ${usageByArch.swin_t.prediction_count} live runs`
                : ' · 0 live runs'}
            </span>
            <Link to="/models/comparison" className="font-semibold text-indigo-700 hover:underline">
              Compare vs DenseNet-121 →
            </Link>
          </div>
        </div>
      </div>

      {/* Live Database Disease Distribution & Research Highlight */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section
          data-testid="live-disease-distribution-card"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2"
        >
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="flex items-center gap-2 text-base font-semibold text-slate-900">
                <BarChart3 className="h-4 w-4 text-sky-700" />
                Live Database Prediction Distribution
              </h2>
              <p className="text-xs text-slate-500">
                Computed directly from stored application predictions ({completedCount} completed runs
                ; separate from CheXpert study metrics).
              </p>
            </div>
            <Link
              to="/research"
              className="inline-flex items-center gap-1 text-xs font-semibold text-sky-700 hover:underline"
            >
              <FlaskConical className="h-3.5 w-3.5" />
              Dataset Research Stats
            </Link>
          </div>

          {completedCount === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-200 p-8 text-center text-sm text-slate-500">
              No completed AI predictions in the database yet. Upload an X-ray and run DenseNet-121 or
              Swin-Tiny to populate live pathology frequencies.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-x-6 gap-y-2.5 sm:grid-cols-2">
              {distribution.map((item) => {
                const barWidth =
                  item.positive_count > 0
                    ? Math.max(4, Math.round((item.positive_count / maxPositive) * 100))
                    : 0
                return (
                  <div key={item.disease_label} className="space-y-1 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium text-slate-800">
                        {item.disease_label}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] text-slate-600">
                        {item.positive_count}/{item.total_evaluated} pos · mean{' '}
                        {(item.mean_confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-sky-600 transition-all"
                        style={{ width: `${barWidth}%` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </section>

        <section className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <GitCompare className="h-4 w-4 text-indigo-600" />
              Research Benchmark Snapshot
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Held-out CheXpert official validation (
              {research?.dataset_counts.official_validation_records ?? 202} frontal images,{' '}
              {research?.dataset_counts.unique_patients_official_valid ?? 200} patients):
            </p>
            <div className="mt-4 space-y-2.5 text-xs">
              <div className="flex items-center justify-between rounded-lg bg-sky-50 px-3 py-2">
                <span className="font-semibold text-sky-900">
                  DenseNet-121 {denseResearch ? `(Ep ${denseResearch.best_epoch})` : ''}
                </span>
                <span className="font-mono font-bold text-sky-900">
                  {denseOfficialAuroc !== null ? `AUROC ${denseOfficialAuroc.toFixed(4)}` : 'Unavailable'}
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-indigo-50 px-3 py-2">
                <span className="font-semibold text-indigo-900">
                  Swin-Tiny {swinResearch ? `(Ep ${swinResearch.best_epoch})` : ''}
                </span>
                <span className="font-mono font-bold text-indigo-900">
                  {swinOfficialAuroc !== null ? `AUROC ${swinOfficialAuroc.toFixed(4)}` : 'Unavailable'}
                </span>
              </div>
              <p className="rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-[11px] text-amber-900">
                {aurocBootstrap && research
                  ? `Bootstrap Δ (${research.bootstrap.bootstrap_replicates.toLocaleString()} replicates): AUROC ${aurocBootstrap.observed_delta >= 0 ? '+' : ''}${aurocBootstrap.observed_delta.toFixed(4)} [${aurocBootstrap.delta_ci_95_lower.toFixed(4)}, ${aurocBootstrap.delta_ci_95_upper.toFixed(4)}]. `
                  : ''}
                Non-controlled training schedules; not clinically validated.
              </p>
            </div>
          </div>
          <div className="mt-4 flex flex-wrap gap-3 border-t border-slate-100 pt-3 text-xs">
            <Link to="/models/comparison" className="font-semibold text-sky-700 hover:underline">
              Full Comparison →
            </Link>
            <Link to="/research" className="font-semibold text-indigo-700 hover:underline">
              Research & Plots →
            </Link>
          </div>
        </section>
      </div>

      {/* Recent Predictions & Recent Activity */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900">Recent Predictions</h2>
            <Link to="/patients" className="text-xs font-medium text-sky-700 hover:underline">
              Browse all patients
            </Link>
          </div>
          {summary.recent_predictions.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-200 p-8 text-center text-sm text-slate-500">
              No AI analyses have been executed yet. Upload a chest X-ray to begin.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                  <tr>
                    <th className="pb-2 pr-3">Patient</th>
                    <th className="pb-2 pr-3">Model</th>
                    <th className="pb-2 pr-3">Status</th>
                    <th className="pb-2 pr-3">Top Score</th>
                    <th className="pb-2 pr-3">Report</th>
                    <th className="pb-2">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {summary.recent_predictions.map((item) => (
                    <tr key={item.prediction_id} data-testid="recent-prediction-row">
                      <td className="py-3 pr-3">
                        <Link
                          to={`/patients/${item.patient_id}`}
                          className="font-medium text-slate-900 hover:text-sky-700"
                        >
                          {item.patient_name}
                        </Link>
                        <p className="text-xs text-slate-500">{item.patient_mrn}</p>
                      </td>
                      <td className="py-3 pr-3 text-xs font-medium text-slate-700">
                        {item.model_name.includes('Swin') ? 'Swin-Tiny' : 'DenseNet-121'}
                      </td>
                      <td className="py-3 pr-3">
                        <PredictionStatusBadge status={item.status} />
                        {item.is_mock_or_test_mode && (
                          <span className="ml-1.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                            TEST
                          </span>
                        )}
                      </td>
                      <td className="py-3 pr-3 text-xs text-slate-700">
                        {item.top_disease ? (
                          <span>
                            {item.top_disease} ({((item.top_probability || 0) * 100).toFixed(1)}%)
                          </span>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className="py-3 pr-3">
                        {item.report_review_status ? (
                          <ReviewStatusBadge status={item.report_review_status} />
                        ) : (
                          <span className="text-xs text-slate-400">No report</span>
                        )}
                      </td>
                      <td className="py-3">
                        <div className="flex gap-2">
                          <Link
                            to={`/predictions/${item.prediction_id}`}
                            className="text-xs font-semibold text-sky-700 hover:underline"
                          >
                            Results
                          </Link>
                          <Link
                            to={`/predictions/${item.prediction_id}/explainability`}
                            className="text-xs font-semibold text-slate-600 hover:underline"
                          >
                            Grad-CAM
                          </Link>
                          {item.report_id && (
                            <Link
                              to={`/reports/${item.report_id}`}
                              className="text-xs font-semibold text-indigo-700 hover:underline"
                            >
                              Report
                            </Link>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-4 text-base font-semibold text-slate-900">Recent Activity</h2>
          {summary.recent_activity.length === 0 ? (
            <p className="text-sm text-slate-500">No recorded audit events yet.</p>
          ) : (
            <ul className="space-y-3">
              {summary.recent_activity.map((event) => (
                <li
                  key={event.id}
                  className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-xs"
                >
                  <p className="font-semibold text-slate-800">{event.action}</p>
                  <p className="mt-0.5 text-slate-600">
                    {event.actor_name || 'System'} · {event.resource_type}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    {new Date(event.created_at).toLocaleString()}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  )
}
