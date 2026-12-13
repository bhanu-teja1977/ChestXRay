import { useEffect, useState } from 'react'
import { Cpu, Eye, Loader2, Sparkles } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import type { ExplanationArtifact, PredictionResultItem } from '../types/api'
import { AuthenticatedImage } from './AuthenticatedImage'
import { TestArtifactBanner } from './StatusBadge'

interface GradCAMPanelProps {
  predictionId: string
  xrayImageUrl: string
  results: PredictionResultItem[]
  modelName?: string
  modelVersion?: string
  initialArtifacts?: ExplanationArtifact[]
  onArtifactGenerated?: (artifact: ExplanationArtifact) => void
}

export function GradCAMPanel({
  predictionId,
  xrayImageUrl,
  results,
  modelName,
  modelVersion,
  initialArtifacts = [],
  onArtifactGenerated,
}: GradCAMPanelProps) {
  const defaultLabel = results[0]?.disease_label || 'Cardiomegaly'
  const [selectedDisease, setSelectedDisease] = useState<string>(defaultLabel)
  const [artifacts, setArtifacts] = useState<ExplanationArtifact[]>(initialArtifacts)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setArtifacts(initialArtifacts)
  }, [initialArtifacts])

  useEffect(() => {
    if (results.length > 0 && !results.some((r) => r.disease_label === selectedDisease)) {
      setSelectedDisease(results[0].disease_label)
    }
  }, [results, selectedDisease])

  const activeArtifact =
    artifacts.find((a) => a.disease_label === selectedDisease) || artifacts[0] || null

  const quickPickLabels = results.slice(0, 5)

  const handleGenerate = async () => {
    setLoading(true)
    setError(null)
    try {
      const artifact = await apiClient.createExplanation(predictionId, selectedDisease)
      setArtifacts((prev) => [
        artifact,
        ...prev.filter((item) => item.id !== artifact.id),
      ])
      if (onArtifactGenerated) {
        onArtifactGenerated(artifact)
      }
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : 'Failed to generate Grad-CAM explanation.',
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <section
      data-testid="gradcam-section"
      className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
    >
      <div className="flex flex-col gap-4 border-b border-slate-100 pb-4 md:flex-row md:items-center md:justify-between">
        <div>
          <h2 className="flex items-center gap-2 text-lg font-semibold text-slate-900">
            <Eye className="h-5 w-5 text-sky-700" />
            Grad-CAM Explainability Viewer
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            Visualizes spatial regions influencing class activation for the model that produced this
            prediction. Attribution aid only — not precise lesion segmentation.
          </p>
          {(modelName || modelVersion) && (
            <p className="mt-1.5 inline-flex items-center gap-1.5 rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
              <Cpu className="h-3 w-3 text-sky-700" />
              Source Architecture: <strong>{modelName || 'CXR Model'}</strong>
              {modelVersion && <code>({modelVersion})</code>}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="text-xs font-medium text-slate-700" htmlFor="gradcam-disease-select">
            Target Disease Class
          </label>
          <select
            id="gradcam-disease-select"
            data-testid="gradcam-disease-select"
            value={selectedDisease}
            onChange={(e) => setSelectedDisease(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
          >
            {results.map((r) => (
              <option key={r.disease_label} value={r.disease_label}>
                {r.disease_label} ({(r.probability * 100).toFixed(1)}%)
              </option>
            ))}
          </select>

          <button
            type="button"
            data-testid="generate-gradcam-button"
            disabled={loading || results.length === 0}
            onClick={handleGenerate}
            className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white transition hover:bg-sky-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Generating Grad-CAM...
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                Generate Grad-CAM
              </>
            )}
          </button>
        </div>
      </div>

      {quickPickLabels.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Top Predictions:
          </span>
          {quickPickLabels.map((item) => {
            const active = selectedDisease === item.disease_label
            return (
              <button
                key={item.disease_label}
                type="button"
                onClick={() => setSelectedDisease(item.disease_label)}
                className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition ${
                  active
                    ? 'border-sky-700 bg-sky-50 text-sky-900'
                    : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                {item.disease_label} ({(item.probability * 100).toFixed(1)}%)
              </button>
            )
          })}
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
        >
          {error}
        </div>
      )}

      {activeArtifact ? (
        <div className="mt-5 space-y-4">
          <TestArtifactBanner
            isTestArtifact={activeArtifact.is_test_artifact}
            message={activeArtifact.disclaimer}
          />

          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-4 py-2.5 text-xs text-slate-700">
            <span>
              <strong>Selected Disease Class:</strong>{' '}
              <span data-testid="gradcam-selected-class">{activeArtifact.disease_label}</span>
            </span>
            <span>
              <strong>Method & Layer:</strong> {activeArtifact.method} (
              <code>{activeArtifact.target_layer}</code>)
            </span>
            <span>
              <strong>Dimensions:</strong> {activeArtifact.heatmap_width} x{' '}
              {activeArtifact.heatmap_height} px
            </span>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="rounded-lg border border-slate-200 p-3">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                1. Original X-ray
              </p>
              <AuthenticatedImage
                src={activeArtifact.original_image_url}
                alt="Original Chest X-ray"
                testId="gradcam-original-image"
                className="h-64 w-full rounded bg-slate-950 object-contain"
              />
            </div>

            <div className="rounded-lg border border-slate-200 p-3">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                2. Normalized Heatmap
              </p>
              <AuthenticatedImage
                src={activeArtifact.heatmap_image_url}
                alt={`Grad-CAM Heatmap for ${activeArtifact.disease_label}`}
                testId="gradcam-heatmap-image"
                className="h-64 w-full rounded bg-slate-950 object-contain"
              />
            </div>

            <div className="rounded-lg border border-slate-200 p-3">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
                3. Grad-CAM Overlay
              </p>
              <AuthenticatedImage
                src={activeArtifact.overlay_image_url}
                alt={`Grad-CAM Overlay for ${activeArtifact.disease_label}`}
                testId="gradcam-overlay-image"
                className="h-64 w-full rounded bg-slate-950 object-contain"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50 px-4 py-2 text-[11px] text-slate-600">
            <span>{activeArtifact.disclaimer}</span>
            <div className="flex items-center gap-2">
              <span>Low activation</span>
              <span
                aria-hidden="true"
                className="inline-block h-2.5 w-24 rounded-full bg-gradient-to-r from-blue-600 via-emerald-400 via-yellow-400 to-red-600"
              />
              <span>High activation</span>
            </div>
          </div>
        </div>
      ) : (
        <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="rounded-lg border border-slate-200 p-3">
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
              Original X-ray
            </p>
            <AuthenticatedImage
              src={xrayImageUrl}
              alt="Original Chest X-ray"
              className="h-64 w-full rounded bg-slate-950 object-contain"
            />
          </div>
          <div className="col-span-1 flex items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-sm text-slate-500 md:col-span-2">
            Select a pathology class above and click <strong>Generate Grad-CAM</strong> to compute the
            class-specific activation heatmap and spatial overlay.
          </div>
        </div>
      )}
    </section>
  )
}
