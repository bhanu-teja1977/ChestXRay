import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ArrowLeft, Eye, FileText, Loader2 } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { GradCAMPanel } from '../components/GradCAMPanel'
import { PredictionStatusBadge, TestArtifactBanner } from '../components/StatusBadge'
import type { ExplanationArtifact, Prediction, XrayImage } from '../types/api'

export function PredictionResultsPage() {
  const { id } = useParams<{ id: string }>()
  const navigate = useNavigate()

  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [xray, setXray] = useState<XrayImage | null>(null)
  const [explanations, setExplanations] = useState<ExplanationArtifact[]>([])
  const [loading, setLoading] = useState(true)
  const [generatingReport, setGeneratingReport] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!id) return
    let active = true
    setLoading(true)
    setError(null)

    apiClient
      .getPrediction(id)
      .then(async (pred) => {
        if (!active) return
        setPrediction(pred)
        const [xrayData, explData] = await Promise.all([
          apiClient.getXray(pred.xray_image_id),
          apiClient.listExplanations(pred.id),
        ])
        if (!active) return
        setXray(xrayData)
        setExplanations(explData)
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof ApiError ? err.message : 'Unable to load prediction results.')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [id])

  const handleGenerateReport = async () => {
    if (!prediction) return
    setGeneratingReport(true)
    setError(null)
    try {
      const report = await apiClient.createReport(prediction.id)
      navigate(`/reports/${report.id}`)
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : 'Failed to generate structured clinical report.',
      )
    } finally {
      setGeneratingReport(false)
    }
  }

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
        Loading prediction analysis...
      </div>
    )
  }

  if (error && !prediction) {
    return (
      <div
        role="alert"
        className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800"
      >
        {error}
      </div>
    )
  }

  if (!prediction) return null

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <Link
            to={`/patients/${prediction.patient_id}`}
            className="inline-flex items-center gap-1 text-sm font-medium text-slate-600 hover:text-slate-900"
          >
            <ArrowLeft className="h-4 w-4" />
            Patient Details
          </Link>
        </div>

        <div className="flex flex-wrap gap-3">
          <Link
            to={`/predictions/${prediction.id}/explainability`}
            data-testid="open-explainability-page-link"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <Eye className="h-4 w-4" />
            Dedicated Grad-CAM View
          </Link>
          <button
            type="button"
            data-testid="generate-report-button"
            disabled={generatingReport || prediction.status !== 'COMPLETED'}
            onClick={handleGenerateReport}
            className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-800 disabled:opacity-60"
          >
            {generatingReport ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Generating Draft Report...
              </>
            ) : (
              <>
                <FileText className="h-4 w-4" />
                Generate Structured Report
              </>
            )}
          </button>
        </div>
      </div>

      <TestArtifactBanner isTestArtifact={prediction.is_mock_or_test_mode} />

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900">AI Disease Classification Results</h1>
            <p className="mt-1 text-xs text-slate-600">
              Model: <strong>{prediction.model_name}</strong> · Version:{' '}
              <code data-testid="prediction-model-version">{prediction.model_version}</code> ·
              Latency:{' '}
              {prediction.inference_time_ms !== null ? `${prediction.inference_time_ms} ms` : '—'}
            </p>
          </div>
          <PredictionStatusBadge status={prediction.status} />
        </div>

        <p className="mt-4 rounded-lg bg-slate-50 p-3 text-sm text-slate-700">
          {prediction.summary_text || prediction.disclaimer}
        </p>

        {error && (
          <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
            {error}
          </div>
        )}

        <div className="mt-6 overflow-x-auto">
          <table className="w-full text-left text-sm" data-testid="prediction-results-table">
            <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
              <tr>
                <th className="pb-2 pr-3">Rank</th>
                <th className="pb-2 pr-3">Pathology Label</th>
                <th className="pb-2 pr-3">Probability</th>
                <th className="pb-2 pr-3">Threshold</th>
                <th className="pb-2 pr-3">Classification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {prediction.results.map((item) => {
                const pct = Math.min(100, Math.max(0, item.probability * 100))
                return (
                  <tr key={item.id} data-testid={`disease-row-${item.disease_label}`}>
                    <td className="py-2.5 pr-3 font-mono text-xs text-slate-500">#{item.rank}</td>
                    <td className="py-2.5 pr-3 font-medium text-slate-900">{item.disease_label}</td>
                    <td className="py-2.5 pr-3">
                      <div className="flex items-center gap-3">
                        <div className="h-2 w-36 overflow-hidden rounded-full bg-slate-200">
                          <div
                            className={`h-full ${item.is_positive ? 'bg-rose-600' : 'bg-sky-600'}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="font-mono text-xs font-semibold text-slate-800">
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-xs text-slate-600">
                      {(item.threshold * 100).toFixed(0)}%
                    </td>
                    <td className="py-2.5 pr-3">
                      {item.is_positive ? (
                        <span className="rounded-full bg-rose-100 px-2.5 py-0.5 text-xs font-semibold text-rose-800">
                          Above Threshold
                        </span>
                      ) : (
                        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
                          Below Threshold
                        </span>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <p className="mt-4 text-xs text-slate-500">{prediction.disclaimer}</p>
      </div>

      {xray && prediction.status === 'COMPLETED' && (
        <GradCAMPanel
          predictionId={prediction.id}
          xrayImageUrl={xray.image_url}
          results={prediction.results}
          initialArtifacts={explanations}
          onArtifactGenerated={(art) =>
            setExplanations((prev) => [art, ...prev.filter((p) => p.id !== art.id)])
          }
        />
      )}
    </div>
  )
}
