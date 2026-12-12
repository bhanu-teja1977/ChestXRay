import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { GradCAMPanel } from '../components/GradCAMPanel'
import type { ExplanationArtifact, Prediction, XrayImage } from '../types/api'

export function ExplainabilityPage() {
  const { id } = useParams<{ id: string }>()
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [xray, setXray] = useState<XrayImage | null>(null)
  const [artifacts, setArtifacts] = useState<ExplanationArtifact[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!id) return
    let active = true
    setLoading(true)
    apiClient
      .getPrediction(id)
      .then(async (pred) => {
        if (!active) return
        setPrediction(pred)
        const [xrayData, expl] = await Promise.all([
          apiClient.getXray(pred.xray_image_id),
          apiClient.listExplanations(pred.id),
        ])
        if (!active) return
        setXray(xrayData)
        setArtifacts(expl)
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof ApiError ? err.message : 'Unable to load explainability view.')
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
        Loading Grad-CAM explainability workspace...
      </div>
    )
  }

  if (error || !prediction || !xray) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        {error || 'Explainability view unavailable.'}
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <Link
          to={`/predictions/${prediction.id}`}
          className="inline-flex items-center gap-1 text-sm font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Prediction Results
        </Link>
      </div>

      <GradCAMPanel
        predictionId={prediction.id}
        xrayImageUrl={xray.image_url}
        results={prediction.results}
        initialArtifacts={artifacts}
      />
    </div>
  )
}
