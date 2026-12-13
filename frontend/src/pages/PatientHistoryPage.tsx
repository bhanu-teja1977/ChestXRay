import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, Calendar, Upload } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { AuthenticatedImage } from '../components/AuthenticatedImage'
import { PredictionStatusBadge, ReviewStatusBadge } from '../components/StatusBadge'
import type { PatientHistory } from '../types/api'

export function PatientHistoryPage() {
  const { id } = useParams<{ id: string }>()
  const [history, setHistory] = useState<PatientHistory | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!id) return
    let active = true
    setLoading(true)
    apiClient
      .getPatientHistory(id)
      .then((data) => {
        if (active) setHistory(data)
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof ApiError ? err.message : 'Unable to load patient history.')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [id])

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
        Loading chronological patient history...
      </div>
    )
  }

  if (error || !history) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        {error || 'Patient history unavailable.'}
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <Link
          to={`/patients/${history.patient.id}`}
          className="inline-flex items-center gap-1 text-sm font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Patient Details
        </Link>

        <Link
          to={`/upload?patientId=${history.patient.id}`}
          className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-800"
        >
          <Upload className="h-4 w-4" />
          New X-ray Upload
        </Link>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <p className="font-mono text-xs font-semibold text-sky-700">
          MRN: {history.patient.mrn}
        </p>
        <h1 className="text-xl font-bold text-slate-900">
          Examination & Report History — {history.patient.full_name}
        </h1>
        <p className="mt-1 text-xs text-slate-500">
          {history.total_xrays} X-rays · {history.total_predictions} predictions ·{' '}
          {history.total_reports} reports
        </p>
      </div>

      {history.entries.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
          No X-ray examinations recorded for this patient yet.
        </div>
      ) : (
        <div className="space-y-5" data-testid="patient-history-list">
          {history.entries.map((entry) => (
            <div
              key={entry.xray_image.id}
              data-testid="patient-history-entry"
              className="grid grid-cols-1 gap-5 rounded-xl border border-slate-200 bg-white p-5 shadow-sm md:grid-cols-4"
            >
              <div className="md:col-span-1">
                <AuthenticatedImage
                  src={entry.xray_image.image_url}
                  alt={entry.xray_image.original_filename}
                  className="h-44 w-full rounded-lg bg-slate-950 object-contain"
                />
                <p className="mt-2 truncate text-xs font-semibold text-slate-800">
                  {entry.xray_image.original_filename}
                </p>
                <p className="flex items-center gap-1 text-[11px] text-slate-500">
                  <Calendar className="h-3 w-3" />
                  {new Date(entry.xray_image.created_at).toLocaleString()}
                </p>
              </div>

              <div className="space-y-3 md:col-span-3">
                <h2 className="text-sm font-semibold text-slate-900">
                  Predictions & Clinical Reports
                </h2>
                {entry.predictions.length === 0 ? (
                  <p className="text-xs text-slate-500">No AI analyses run on this X-ray yet.</p>
                ) : (
                  entry.predictions.map((pred) => {
                    const rep = entry.reports.find((r) => r.prediction_id === pred.id)
                    const predExpls = entry.explanations.filter((e) => e.prediction_id === pred.id)
                    const topResult = pred.results[0]
                    const isSwin = pred.model_name.includes('Swin')
                    return (
                      <div
                        key={pred.id}
                        className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <PredictionStatusBadge status={pred.status} />
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                                isSwin
                                  ? 'bg-indigo-100 text-indigo-800'
                                  : 'bg-sky-100 text-sky-800'
                              }`}
                            >
                              {isSwin ? 'Swin-Tiny' : 'DenseNet-121'}
                            </span>
                            <span className="font-mono text-slate-700">{pred.model_version}</span>
                            {pred.inference_time_ms !== null && (
                              <span className="text-slate-500">
                                ({pred.inference_time_ms} ms)
                              </span>
                            )}
                            {pred.is_mock_or_test_mode && (
                              <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                                TEST DOUBLE
                              </span>
                            )}
                          </div>
                          {rep && <ReviewStatusBadge status={rep.review_status} />}
                        </div>

                        {topResult && (
                          <p className="mt-2 text-slate-700">
                            Top Score: <strong>{topResult.disease_label}</strong> (
                            {(topResult.probability * 100).toFixed(1)}%) · Grad-CAM artifacts:{' '}
                            <strong>{predExpls.length}</strong>
                          </p>
                        )}

                        <div className="mt-3 flex flex-wrap gap-4 font-semibold">
                          <Link
                            to={`/predictions/${pred.id}`}
                            className="text-sky-700 hover:underline"
                          >
                            Open Prediction & Grad-CAM
                          </Link>
                          {rep && (
                            <Link
                              to={`/reports/${rep.id}`}
                              className="text-indigo-700 hover:underline"
                            >
                              Open Report ({rep.review_status})
                            </Link>
                          )}
                        </div>
                      </div>
                    )
                  })
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
