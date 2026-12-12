import type { PredictionStatus, ReviewStatus } from '../types/api'

const REVIEW_STYLES: Record<ReviewStatus, string> = {
  DRAFT: 'bg-slate-100 text-slate-700 border-slate-300',
  PENDING_REVIEW: 'bg-amber-50 text-amber-800 border-amber-300',
  APPROVED: 'bg-emerald-50 text-emerald-800 border-emerald-300',
  REJECTED: 'bg-rose-50 text-rose-800 border-rose-300',
}

const PREDICTION_STYLES: Record<PredictionStatus, string> = {
  PENDING: 'bg-slate-100 text-slate-700 border-slate-300',
  PROCESSING: 'bg-sky-50 text-sky-800 border-sky-300',
  COMPLETED: 'bg-emerald-50 text-emerald-800 border-emerald-300',
  FAILED: 'bg-rose-50 text-rose-800 border-rose-300',
  UNAVAILABLE: 'bg-amber-50 text-amber-800 border-amber-300',
}

export function ReviewStatusBadge({ status }: { status: ReviewStatus }) {
  return (
    <span
      data-testid="review-status-badge"
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${REVIEW_STYLES[status]}`}
    >
      {status.replace('_', ' ')}
    </span>
  )
}

export function PredictionStatusBadge({ status }: { status: PredictionStatus }) {
  return (
    <span
      data-testid="prediction-status-badge"
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${PREDICTION_STYLES[status]}`}
    >
      {status}
    </span>
  )
}

export function TestArtifactBanner({
  isTestArtifact,
  message,
}: {
  isTestArtifact: boolean
  message?: string
}) {
  if (!isTestArtifact) return null
  return (
    <div
      role="alert"
      data-testid="test-mode-warning-banner"
      className="rounded-lg border-2 border-amber-400 bg-amber-50 px-4 py-3 text-sm text-amber-950"
    >
      <p className="font-bold">INTEGRATION TEST MODE — NON-CLINICAL TEST DOUBLE</p>
      <p className="mt-0.5 text-xs text-amber-900">
        {message ||
          'Generated using deterministic un-trained weights solely for software integration testing. Do NOT use as clinical advice or diagnosis.'}
      </p>
    </div>
  )
}
