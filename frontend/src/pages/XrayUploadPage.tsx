import { ChangeEvent, FormEvent, useEffect, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  FileImage,
  GitCompare,
  Loader2,
  Play,
  Upload,
} from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import type {
  AnalysisExecutionMode,
  ModelStatus,
  Patient,
  PredictionCompareResponse,
  XrayImage,
} from '../types/api'

const ALLOWED_EXT_REGEX = /\.(png|jpe?g|dcm|dicom)$/i

function formatParams(count?: number | null): string {
  if (!count) return '—'
  return `${(count / 1_000_000).toFixed(2)}M params`
}

export function XrayUploadPage() {
  const [searchParams] = useSearchParams()
  const preselectedPatientId = searchParams.get('patientId') || ''
  const navigate = useNavigate()

  const [patients, setPatients] = useState<Patient[]>([])
  const [selectedPatientId, setSelectedPatientId] = useState(preselectedPatientId)
  const [viewPosition, setViewPosition] = useState('PA')
  const [clinicalIndication, setClinicalIndication] = useState('')
  const [studyDate, setStudyDate] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploading, setUploading] = useState(false)
  const [uploadedXray, setUploadedXray] = useState<XrayImage | null>(null)
  const [selectedMode, setSelectedMode] = useState<AnalysisExecutionMode>('densenet121')
  const [analyzing, setAnalyzing] = useState(false)
  const [comparisonOutput, setComparisonOutput] = useState<PredictionCompareResponse | null>(null)
  const [primaryStatus, setPrimaryStatus] = useState<ModelStatus | null>(null)
  const [comparisonStatus, setComparisonStatus] = useState<ModelStatus | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    apiClient
      .listPatients('', 1, 100)
      .then((res) => {
        setPatients(res.items)
        if (!preselectedPatientId && res.items.length > 0) {
          setSelectedPatientId((prev) => prev || res.items[0].id)
        }
      })
      .catch(() => {})

    apiClient
      .getModelsStatus()
      .then((res) => {
        setPrimaryStatus(res.primary_model)
        setComparisonStatus(res.comparison_model)
      })
      .catch(() => {})
  }, [preselectedPatientId])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const activeSingleStatus =
    selectedMode === 'swin_t' ? comparisonStatus : primaryStatus
  const analysisUnavailable =
    selectedMode === 'compare'
      ? Boolean(
          (primaryStatus && !primaryStatus.inference_available) ||
            (comparisonStatus && !comparisonStatus.inference_available),
        )
      : Boolean(activeSingleStatus && !activeSingleStatus.inference_available)

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    setError(null)
    setUploadedXray(null)
    setComparisonOutput(null)
    setUploadProgress(0)
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
      setPreviewUrl(null)
    }

    const picked = e.target.files?.[0] || null
    if (!picked) {
      setFile(null)
      return
    }
    if (!ALLOWED_EXT_REGEX.test(picked.name)) {
      setFile(picked)
      setError('Invalid file extension. Please upload a PNG, JPEG/JPG, or DICOM chest X-ray.')
      return
    }
    setFile(picked)
    if (/\.(png|jpe?g)$/i.test(picked.name) && typeof URL.createObjectURL === 'function') {
      setPreviewUrl(URL.createObjectURL(picked))
    }
  }

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    setComparisonOutput(null)
    if (!selectedPatientId) {
      setError('Please select a patient record before uploading.')
      return
    }
    if (!file) {
      setError('Please select a chest X-ray image file to upload.')
      return
    }

    setUploading(true)
    setUploadProgress(0)
    try {
      const record = await apiClient.uploadXray(
        {
          patientId: selectedPatientId,
          file,
          viewPosition,
          clinicalIndication,
          studyDate,
        },
        (percent) => setUploadProgress(percent),
      )
      setUploadedXray(record)
    } catch (err) {
      setUploadProgress(0)
      setError(
        err instanceof ApiError
          ? err.message
          : 'Upload rejected. Verify file format and image integrity.',
      )
    } finally {
      setUploading(false)
    }
  }

  const handleStartAnalysis = async () => {
    if (!uploadedXray) return
    setAnalyzing(true)
    setError(null)
    setComparisonOutput(null)
    try {
      if (selectedMode === 'compare') {
        const cmp = await apiClient.comparePredictions(uploadedXray.id)
        setComparisonOutput(cmp)
        return
      }

      let pred = await apiClient.createPrediction(uploadedXray.id, selectedMode)
      let attempts = 0
      while (
        (pred.status === 'PENDING' || pred.status === 'PROCESSING') &&
        attempts < 20
      ) {
        await new Promise((r) => setTimeout(r, 350))
        const st = await apiClient.getPredictionStatus(pred.id)
        if (st.status !== 'PENDING' && st.status !== 'PROCESSING') {
          pred = await apiClient.getPrediction(pred.id)
          break
        }
        attempts += 1
      }
      navigate(`/predictions/${pred.id}`)
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : 'Unable to run AI inference on the uploaded X-ray.',
      )
    } finally {
      setAnalyzing(false)
    }
  }

  const denseScoresByLabel = Object.fromEntries(
    (comparisonOutput?.densenet121.prediction?.results || []).map((r) => [r.disease_label, r]),
  )
  const swinScoresByLabel = Object.fromEntries(
    (comparisonOutput?.swin_t.prediction?.results || []).map((r) => [r.disease_label, r]),
  )
  const compareLabels =
    comparisonOutput?.densenet121.prediction?.results.map((r) => r.disease_label) ||
    comparisonOutput?.swin_t.prediction?.results.map((r) => r.disease_label) ||
    []

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Upload & Analyze Chest X-ray
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Files are verified by binary header and pixel decoding, preprocessed to 224×224 RGB,
            stored privately, and scored using DenseNet-121 or Swin-Tiny.
          </p>
        </div>
        <Link
          to="/models/comparison"
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <GitCompare className="h-3.5 w-3.5 text-sky-700" />
          Compare Benchmarks
        </Link>
      </div>

      {analysisUnavailable && (
        <div
          role="alert"
          className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900"
        >
          <p className="font-semibold">
            AI Inference Currently Unavailable (
            {selectedMode === 'compare'
              ? primaryStatus && !primaryStatus.inference_available
                ? primaryStatus.status_code
                : comparisonStatus?.status_code
              : activeSingleStatus?.status_code}
            )
          </p>
          <p className="mt-1 text-xs">
            {selectedMode === 'compare'
              ? primaryStatus && !primaryStatus.inference_available
                ? primaryStatus.message
                : comparisonStatus?.message
              : activeSingleStatus?.message}
          </p>
        </div>
      )}

      {activeSingleStatus && activeSingleStatus.is_mock_or_test_mode && (
        <div
          role="alert"
          className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950"
        >
          <p className="font-semibold">Integration Test Mode Active</p>
          <p className="mt-1 text-xs">{activeSingleStatus.message}</p>
        </div>
      )}

      {/* AI Model Selector */}
      <section
        data-testid="analysis-model-selector"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Cpu className="h-4 w-4 text-sky-700" />
            Select AI Inference Architecture
          </h2>
          <span className="text-[11px] text-slate-500">
            DenseNet-121 is the default primary model.
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <button
            type="button"
            data-testid="select-model-densenet121"
            onClick={() => setSelectedMode('densenet121')}
            className={`rounded-xl border p-3.5 text-left transition ${
              selectedMode === 'densenet121'
                ? 'border-sky-700 bg-sky-50/70 ring-1 ring-sky-700'
                : 'border-slate-200 bg-white hover:bg-slate-50'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-bold text-slate-900">DenseNet-121</span>
              <span className="rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-bold text-sky-800">
                Primary
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-600">
              {primaryStatus?.model_version || 'densenet121'} ·{' '}
              {formatParams(primaryStatus?.parameter_count)}
            </p>
            <p className="mt-1 text-[11px] font-medium text-slate-700">
              Official AUROC: 0.8516 · Epoch 4
            </p>
          </button>

          <button
            type="button"
            data-testid="select-model-swin_t"
            onClick={() => setSelectedMode('swin_t')}
            className={`rounded-xl border p-3.5 text-left transition ${
              selectedMode === 'swin_t'
                ? 'border-indigo-700 bg-indigo-50/70 ring-1 ring-indigo-700'
                : 'border-slate-200 bg-white hover:bg-slate-50'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-bold text-slate-900">Swin-Tiny</span>
              <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-bold text-indigo-800">
                Comparison
              </span>
            </div>
            <p className="mt-1 text-[11px] text-slate-600">
              {comparisonStatus?.model_version || 'swin_t'} ·{' '}
              {formatParams(comparisonStatus?.parameter_count)}
            </p>
            <p className="mt-1 text-[11px] font-medium text-slate-700">
              Official AUROC: 0.7190 · Epoch 8
            </p>
          </button>

          <button
            type="button"
            data-testid="select-model-compare"
            onClick={() => setSelectedMode('compare')}
            className={`rounded-xl border p-3.5 text-left transition ${
              selectedMode === 'compare'
                ? 'border-slate-900 bg-slate-100 ring-1 ring-slate-900'
                : 'border-slate-200 bg-white hover:bg-slate-50'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-bold text-slate-900">Compare Both Models</span>
              <GitCompare className="h-4 w-4 text-slate-700" />
            </div>
            <p className="mt-1 text-[11px] text-slate-600">
              Runs DenseNet-121 and Swin-Tiny side-by-side on the uploaded radiograph.
            </p>
            <p className="mt-1 text-[11px] font-medium text-slate-700">
              Shows prediction overlap & per-model Grad-CAM links
            </p>
          </button>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <form
          onSubmit={handleUpload}
          className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
        >
          <div>
            <label
              htmlFor="upload-patient-select"
              className="mb-1 block text-sm font-medium text-slate-700"
            >
              Select Patient *
            </label>
            <select
              id="upload-patient-select"
              data-testid="upload-patient-select"
              value={selectedPatientId}
              onChange={(e) => setSelectedPatientId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
            >
              <option value="">-- Choose a patient --</option>
              {patients.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.full_name} ({p.mrn})
                </option>
              ))}
            </select>
            {patients.length === 0 && (
              <p className="mt-1 text-xs text-slate-500">
                No patients found.{' '}
                <Link to="/patients/new" className="font-semibold text-sky-700 hover:underline">
                  Register a patient first
                </Link>
                .
              </p>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="view-position"
                className="mb-1 block text-sm font-medium text-slate-700"
              >
                View Position
              </label>
              <select
                id="view-position"
                value={viewPosition}
                onChange={(e) => setViewPosition(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              >
                <option value="PA">PA (Posteroanterior)</option>
                <option value="AP">AP (Anteroposterior)</option>
                <option value="LATERAL">Lateral</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="study-date"
                className="mb-1 block text-sm font-medium text-slate-700"
              >
                Study Date
              </label>
              <input
                id="study-date"
                type="date"
                value={studyDate}
                onChange={(e) => setStudyDate(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="clinical-indication"
              className="mb-1 block text-sm font-medium text-slate-700"
            >
              Clinical Indication
            </label>
            <input
              id="clinical-indication"
              data-testid="clinical-indication"
              type="text"
              value={clinicalIndication}
              onChange={(e) => setClinicalIndication(e.target.value)}
              placeholder="e.g., Cough, dyspnea evaluation"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
            />
          </div>

          <div>
            <label htmlFor="xray-file-input" className="mb-1 block text-sm font-medium text-slate-700">
              Chest X-ray File (PNG, JPEG, or DICOM) *
            </label>
            <input
              id="xray-file-input"
              data-testid="xray-file-input"
              type="file"
              accept=".png,.jpg,.jpeg,.dcm,.dicom,image/png,image/jpeg,application/dicom"
              onChange={handleFileChange}
              className="block w-full cursor-pointer rounded-lg border border-slate-300 bg-slate-50 p-2 text-xs text-slate-700 file:mr-3 file:rounded-md file:border-0 file:bg-sky-700 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-sky-800"
            />
          </div>

          {uploading && (
            <div data-testid="upload-progress-bar" className="space-y-1">
              <div className="flex justify-between text-xs text-slate-600">
                <span>Uploading securely...</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full bg-sky-600 transition-all"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}

          {error && (
            <div
              role="alert"
              data-testid="upload-error"
              className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            data-testid="upload-submit-button"
            disabled={uploading || !file}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {uploading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Validating & Uploading...
              </>
            ) : (
              <>
                <Upload className="h-4 w-4" />
                Validate & Upload X-ray
              </>
            )}
          </button>
        </form>

        {/* Preview & Run Analysis Panel */}
        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Image Preview & Analysis</h2>
            <div className="mt-4 flex h-64 items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-slate-950">
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Selected X-ray Preview"
                  data-testid="upload-image-preview"
                  className="max-h-full max-w-full object-contain"
                />
              ) : file ? (
                <div className="text-center text-slate-300">
                  <FileImage className="mx-auto h-10 w-10 text-sky-400" />
                  <p className="mt-2 text-xs">{file.name}</p>
                  <p className="text-[11px] text-slate-400">
                    {(file.size / 1024).toFixed(1)} KB
                  </p>
                </div>
              ) : (
                <p className="text-xs text-slate-400">Select an X-ray file to preview</p>
              )}
            </div>
          </div>

          {uploadedXray && (
            <div className="mt-4 space-y-4">
              <div
                data-testid="upload-success-banner"
                className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-900"
              >
                <div className="flex items-center gap-2 font-semibold">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  Upload validated & stored privately
                </div>
                <p className="mt-1">
                  Format: {uploadedXray.file_format} · {uploadedXray.width}x{uploadedXray.height} px
                  · SHA-256: {uploadedXray.sha256_checksum.slice(0, 12)}…
                </p>
              </div>

              <button
                type="button"
                data-testid="start-analysis-button"
                disabled={analyzing || analysisUnavailable}
                onClick={handleStartAnalysis}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-sky-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-sky-800 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {analyzing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Processing AI Analysis...
                  </>
                ) : analysisUnavailable ? (
                  <>
                    <AlertCircle className="h-4 w-4" />
                    AI Inference Unavailable
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    {selectedMode === 'compare'
                      ? 'Run Side-by-Side Comparison'
                      : selectedMode === 'swin_t'
                        ? 'Run Swin-Tiny Analysis'
                        : 'Start AI Analysis'}
                  </>
                )}
              </button>
            </div>
          )}
        </div>
      </div>

      {comparisonOutput && (
        <section
          data-testid="dual-comparison-results"
          className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div>
              <h2 className="text-lg font-bold text-slate-900">
                Side-by-Side AI Model Comparison
              </h2>
              <p className="mt-0.5 text-xs text-slate-600">{comparisonOutput.disclaimer}</p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="rounded-full bg-slate-100 px-3 py-1 font-semibold text-slate-800">
                Top Agreement:{' '}
                {comparisonOutput.top_agreement === null
                  ? 'N/A'
                  : comparisonOutput.top_agreement
                    ? 'Aligned'
                    : 'Divergent'}
              </span>
              {comparisonOutput.positive_label_overlap.length > 0 && (
                <span className="rounded-full bg-sky-100 px-3 py-1 font-semibold text-sky-900">
                  Shared Positive: {comparisonOutput.positive_label_overlap.join(', ')}
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[comparisonOutput.densenet121, comparisonOutput.swin_t].map((entry) => (
              <div
                key={entry.architecture}
                className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-bold text-slate-900">
                    {entry.architecture === 'densenet121'
                      ? 'DenseNet-121 (Primary)'
                      : 'Swin-Tiny (Comparison)'}
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                      entry.available
                        ? 'bg-emerald-100 text-emerald-800'
                        : 'bg-rose-100 text-rose-800'
                    }`}
                  >
                    {entry.available ? 'Completed' : entry.status_code}
                  </span>
                </div>
                <p className="mt-1 text-slate-600">{entry.message}</p>
                {entry.prediction && (
                  <div className="mt-3 flex flex-wrap gap-3">
                    <Link
                      to={`/predictions/${entry.prediction.id}`}
                      className="font-semibold text-sky-700 hover:underline"
                    >
                      Open Results & Report →
                    </Link>
                    <Link
                      to={`/predictions/${entry.prediction.id}/explainability`}
                      className="font-semibold text-indigo-700 hover:underline"
                    >
                      Grad-CAM ({entry.architecture}) →
                    </Link>
                  </div>
                )}
              </div>
            ))}
          </div>

          {compareLabels.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 uppercase text-slate-500">
                  <tr>
                    <th className="py-2 pr-3">Pathology Label</th>
                    <th className="py-2 pr-3">DenseNet-121 Score</th>
                    <th className="py-2 pr-3">Swin-Tiny Score</th>
                    <th className="py-2">Absolute Δ</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {compareLabels.map((label) => {
                    const d = denseScoresByLabel[label]
                    const s = swinScoresByLabel[label]
                    const diff =
                      d && s ? `${(Math.abs(d.probability - s.probability) * 100).toFixed(1)}%` : '—'
                    return (
                      <tr key={label}>
                        <td className="py-2 pr-3 font-medium text-slate-900">{label}</td>
                        <td className="py-2 pr-3 font-mono">
                          {d ? (
                            <span className={d.is_positive ? 'font-bold text-rose-700' : 'text-slate-700'}>
                              {(d.probability * 100).toFixed(1)}% (thr {(d.threshold * 100).toFixed(0)}%)
                            </span>
                          ) : (
                            'Unavailable'
                          )}
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          {s ? (
                            <span className={s.is_positive ? 'font-bold text-rose-700' : 'text-slate-700'}>
                              {(s.probability * 100).toFixed(1)}% (thr {(s.threshold * 100).toFixed(0)}%)
                            </span>
                          ) : (
                            'Unavailable'
                          )}
                        </td>
                        <td className="py-2 font-mono text-slate-600">{diff}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  )
}
