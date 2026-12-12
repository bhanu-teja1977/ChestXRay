import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Cpu,
  FileText,
  Image as ImageIcon,
  Plus,
  Upload,
  Users,
} from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { PredictionStatusBadge, ReviewStatusBadge } from '../components/StatusBadge'
import type { DashboardSummary } from '../types/api'

export function DashboardPage() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    apiClient
      .getDashboardSummary()
      .then((data) => {
        if (active) setSummary(data)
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
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
        Loading clinical dashboard metrics from database...
      </div>
    )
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

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Clinical Decision Support Dashboard</h1>
          <p className="mt-1 text-sm text-slate-600">
            Live database statistics, AI model readiness, recent analyses, and pending reviews.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <Link
            to="/patients/new"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <Plus className="h-4 w-4" />
            Register Patient
          </Link>
          <Link
            to="/upload"
            className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-800"
          >
            <Upload className="h-4 w-4" />
            Upload Chest X-ray
          </Link>
        </div>
      </div>

      {/* KPI Metrics */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-slate-500">
            <span className="text-xs font-semibold uppercase tracking-wide">Permitted Patients</span>
            <Users className="h-4 w-4 text-sky-600" />
          </div>
          <p data-testid="stat-total-patients" className="mt-2 text-3xl font-bold text-slate-900">
            {summary.total_patients}
          </p>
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
            {summary.total_xray_images} total uploaded X-rays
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
          {!primary.is_trained && (
            <p className="mt-2 text-[11px] text-slate-600">{primary.instructions}</p>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Activity className="h-5 w-5 text-slate-700" />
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
                  ? 'bg-emerald-100 text-emerald-800'
                  : 'bg-slate-100 text-slate-700'
              }`}
            >
              {comparison.is_trained ? 'Trained Ready' : 'Not Trained'}
            </span>
          </div>
          <p className="mt-3 text-xs text-slate-700">{comparison.message}</p>
          <p className="mt-2 text-[11px] text-slate-500">{comparison.instructions}</p>
        </div>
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
