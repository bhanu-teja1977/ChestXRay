import { FormEvent, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, CheckCircle2, FileWarning, Save, XCircle } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { AuthenticatedImage } from '../components/AuthenticatedImage'
import { ReviewStatusBadge, TestArtifactBanner } from '../components/StatusBadge'
import type { Report, ReviewDecision } from '../types/api'

export function ReportReviewPage() {
  const { id } = useParams<{ id: string }>()
  const [report, setReport] = useState<Report | null>(null)
  const [title, setTitle] = useState('')
  const [observations, setObservations] = useState('')
  const [reviewComments, setReviewComments] = useState('')
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [reviewing, setReviewing] = useState(false)
  const [successMsg, setSuccessMsg] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!id) return
    let active = true
    setLoading(true)
    apiClient
      .getReport(id)
      .then((data) => {
        if (!active) return
        setReport(data)
        setTitle(data.title)
        setObservations(data.professional_observations)
      })
      .catch((err) => {
        if (active) setError(err instanceof ApiError ? err.message : 'Unable to load report.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [id])

  const handleSaveObservations = async (e: FormEvent) => {
    e.preventDefault()
    if (!report) return
    setSaving(true)
    setError(null)
    setSuccessMsg(null)
    try {
      const updated = await apiClient.updateReport(report.id, {
        title: title.trim() || report.title,
        professional_observations: observations,
      })
      setReport(updated)
      setObservations(updated.professional_observations)
      setSuccessMsg('Professional observations saved.')
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to save report edits.')
    } finally {
      setSaving(false)
    }
  }

  const handleReviewDecision = async (decision: ReviewDecision) => {
    if (!report) return
    setReviewing(true)
    setError(null)
    setSuccessMsg(null)
    try {
      const updated = await apiClient.reviewReport(report.id, {
        decision,
        comments: reviewComments.trim() || undefined,
      })
      setReport(updated)
      setReviewComments('')
      setSuccessMsg(`Report marked as ${decision}.`)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to submit review decision.')
    } finally {
      setReviewing(false)
    }
  }

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
        Loading structured clinical report...
      </div>
    )
  }

  if (error && !report) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        {error}
      </div>
    )
  }

  if (!report) return null

  const isLockedApproved = report.review_status === 'APPROVED'

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <Link
            to={`/predictions/${report.prediction_id}`}
            className="inline-flex items-center gap-1 text-sm font-medium text-slate-600 hover:text-slate-900"
          >
            <ArrowLeft className="h-4 w-4" />
            Prediction Results
          </Link>
          <Link
            to={`/patients/${report.patient_id}/history`}
            className="text-sm font-medium text-sky-700 hover:underline"
          >
            Patient History
          </Link>
        </div>

        <div className="flex items-center gap-2">
          {report.is_ai_generated_draft && (
            <span
              data-testid="ai-draft-badge"
              className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-100 px-3 py-1 text-xs font-bold text-amber-900"
            >
              <FileWarning className="h-3.5 w-3.5" />
              AI-GENERATED DRAFT — REQUIRES REVIEW
            </span>
          )}
          <ReviewStatusBadge status={report.review_status} />
        </div>
      </div>

      <TestArtifactBanner isTestArtifact={report.is_test_artifact} message={report.disclaimer} />

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800"
        >
          {error}
        </div>
      )}
      {successMsg && (
        <div
          data-testid="report-success-banner"
          className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800"
        >
          {successMsg}
        </div>
      )}

      {/* Structured Header: Patient & Examination Details */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-2">
          <div>
            <h1 className="text-xl font-bold text-slate-900">{report.title}</h1>
            <p className="mt-1 text-xs text-slate-500">
              Model: <strong>{report.model_name}</strong> ({report.model_version}) · Authored by:{' '}
              {report.author_name}
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs sm:grid-cols-2">
            <div>
              <p className="font-semibold uppercase text-slate-500">Patient Reference</p>
              <p className="mt-1 font-semibold text-slate-900">
                {report.patient_reference.full_name}
              </p>
              <p className="text-slate-600">MRN: {report.patient_reference.mrn}</p>
              <p className="text-slate-600">
                DOB: {report.patient_reference.date_of_birth} · Sex: {report.patient_reference.sex}
              </p>
            </div>
            <div>
              <p className="font-semibold uppercase text-slate-500">Examination Details</p>
              <p className="mt-1 font-semibold text-slate-900">
                {report.examination_details.original_filename}
              </p>
              <p className="text-slate-600">
                Modality: {report.examination_details.modality} · View:{' '}
                {report.examination_details.view_position || 'N/A'}
              </p>
              <p className="text-slate-600">
                Resolution: {report.examination_details.width}x{report.examination_details.height}{' '}
                px
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-sky-200 bg-sky-50/40 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-bold text-slate-900">
                Section A — AI-Assisted Decision-Support Draft (Non-Diagnostic)
              </h2>
              <span className="rounded bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 shadow-xs">
                Requires clinician verification
              </span>
            </div>

            <pre
              data-testid="ai-draft-impression"
              className="whitespace-pre-wrap rounded-lg border border-slate-200 bg-white p-4 font-sans text-sm text-slate-800"
            >
              {report.ai_draft_impression}
            </pre>

            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                All Model Output Probabilities ({report.predicted_findings.length} Labels)
              </h3>
              <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
                {report.predicted_findings.map((f) => (
                  <div
                    key={f.disease_label}
                    className={`flex items-center justify-between rounded border px-3 py-1.5 text-xs ${
                      f.is_positive
                        ? 'border-rose-200 bg-rose-50/70'
                        : 'border-slate-200 bg-white'
                    }`}
                  >
                    <span className="font-medium text-slate-800">{f.disease_label}</span>
                    <span className="font-mono font-semibold text-slate-700">
                      {(f.probability * 100).toFixed(1)}%{' '}
                      <span className="text-[10px] font-normal text-slate-500">
                        (thr {(f.threshold * 100).toFixed(0)}%)
                      </span>
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Editable Healthcare Professional Observations & Final Clinical Sign-Off */}
          <form
            onSubmit={handleSaveObservations}
            className="space-y-4 rounded-xl border border-emerald-200 bg-emerald-50/30 p-4"
          >
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                Section B — Healthcare Professional Review & Clinical Documentation
              </h2>
              <p className="text-xs text-slate-600">
                Final diagnostic interpretation belongs strictly to the reviewing clinician, separate
                from automated model outputs.
              </p>
            </div>
            <div>
              <label htmlFor="report-title" className="mb-1 block text-xs font-medium text-slate-700">
                Report Title
              </label>
              <input
                id="report-title"
                type="text"
                disabled={isLockedApproved}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm disabled:bg-slate-100"
              />
            </div>

            <div>
              <label
                htmlFor="professional-observations"
                className="mb-1 block text-sm font-semibold text-slate-900"
              >
                Healthcare Professional Observations
              </label>
              <textarea
                id="professional-observations"
                data-testid="professional-observations-input"
                rows={4}
                disabled={isLockedApproved}
                value={observations}
                onChange={(e) => setObservations(e.target.value)}
                placeholder="Document clinical correlation, radiographic findings, and follow-up plan..."
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none disabled:bg-slate-100"
              />
            </div>

            {!isLockedApproved && (
              <button
                type="submit"
                data-testid="save-report-button"
                disabled={saving}
                className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
              >
                <Save className="h-4 w-4" />
                {saving ? 'Saving...' : 'Save Observations'}
              </button>
            )}
          </form>
        </div>

        {/* Right Sidebar: X-ray + Explainability Refs + Professional Review Actions */}
        <div className="space-y-6">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="mb-3 text-sm font-semibold text-slate-900">Source Radiograph</h2>
            <AuthenticatedImage
              src={report.examination_details.image_url}
              alt="Examination Chest X-ray"
              className="h-56 w-full rounded bg-slate-950 object-contain"
            />
            {report.explainability_references.length > 0 && (
              <div className="mt-4 space-y-2">
                <p className="text-xs font-semibold text-slate-700">
                  Attached Explainability Artifacts
                </p>
                {report.explainability_references.map((ref) => (
                  <div
                    key={ref.artifact_id}
                    className="rounded border border-slate-200 bg-slate-50 p-2 text-xs"
                  >
                    <p className="font-medium text-slate-800">
                      {ref.method}: {ref.disease_label}
                    </p>
                    <p className="text-[11px] text-slate-500">Layer: {ref.target_layer}</p>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-base font-semibold text-slate-900">Professional Review</h2>
            <p className="mt-1 text-xs text-slate-500">
              Approve or reject this AI-assisted report draft with clinical review comments.
            </p>

            <div className="mt-4 space-y-3">
              <div>
                <label
                  htmlFor="review-comments"
                  className="mb-1 block text-xs font-medium text-slate-700"
                >
                  Review Comments
                </label>
                <textarea
                  id="review-comments"
                  data-testid="review-comments-input"
                  rows={3}
                  value={reviewComments}
                  onChange={(e) => setReviewComments(e.target.value)}
                  placeholder="Optional justification or clinical review notes..."
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
                />
              </div>

              <div className="flex gap-3">
                <button
                  type="button"
                  data-testid="approve-report-button"
                  disabled={reviewing}
                  onClick={() => handleReviewDecision('APPROVED')}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-2 text-sm font-semibold text-white hover:bg-emerald-800 disabled:opacity-60"
                >
                  <CheckCircle2 className="h-4 w-4" />
                  Approve
                </button>
                <button
                  type="button"
                  data-testid="reject-report-button"
                  disabled={reviewing}
                  onClick={() => handleReviewDecision('REJECTED')}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-rose-700 px-3 py-2 text-sm font-semibold text-white hover:bg-rose-800 disabled:opacity-60"
                >
                  <XCircle className="h-4 w-4" />
                  Reject
                </button>
              </div>
            </div>

            {report.reviews.length > 0 && (
              <div className="mt-5 border-t border-slate-100 pt-4">
                <h3 className="text-xs font-semibold uppercase text-slate-500">Review Log</h3>
                <ul className="mt-2 space-y-2.5" data-testid="review-history-list">
                  {report.reviews.map((rev) => (
                    <li
                      key={rev.id}
                      className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-slate-900">{rev.reviewer_name}</span>
                        <ReviewStatusBadge status={rev.decision} />
                      </div>
                      <p className="text-[11px] text-slate-500">{rev.reviewer_email}</p>
                      {rev.comments && <p className="mt-1 text-slate-700">{rev.comments}</p>}
                      <p className="mt-1 text-[11px] text-slate-400">
                        Reviewed: {new Date(rev.reviewed_at).toLocaleString()}
                      </p>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
