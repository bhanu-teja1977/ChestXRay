import { ChangeEvent, FormEvent, useEffect, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { AlertCircle, CheckCircle2, FileImage, Loader2, Play, Upload } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import type { ModelStatus, Patient, XrayImage } from '../types/api'

const ALLOWED_EXT_REGEX = /\.(png|jpe?g|dcm|dicom)$/i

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
  const [analyzing, setAnalyzing] = useState(false)
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null)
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
      .then((res) => setModelStatus(res.primary_model))
      .catch(() => {})
  }, [preselectedPatientId])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    setError(null)
    setUploadedXray(null)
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
    if (/\.(png|jpe?g)$/i.test(picked.name)) {
      setPreviewUrl(URL.createObjectURL(picked))
    }
  }

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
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
    try {
      let pred = await apiClient.createPrediction(uploadedXray.id)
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

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Upload Chest X-ray Examination</h1>
        <p className="mt-1 text-sm text-slate-600">
          Files are verified by binary header and pixel decoding, stored privately, and never
          exposed publicly.
        </p>
      </div>

      {modelStatus && !modelStatus.inference_available && (
        <div
          role="alert"
          className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900"
        >
          <p className="font-semibold">AI Inference Currently Unavailable ({modelStatus.status_code})</p>
          <p className="mt-1 text-xs">{modelStatus.message}</p>
        </div>
      )}

      {modelStatus && modelStatus.is_mock_or_test_mode && (
        <div
          role="alert"
          className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950"
        >
          <p className="font-semibold">Integration Test Mode Active</p>
          <p className="mt-1 text-xs">{modelStatus.message}</p>
        </div>
      )}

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
                disabled={analyzing}
                onClick={handleStartAnalysis}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-sky-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-sky-800 disabled:opacity-60"
              >
                {analyzing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Processing AI Analysis...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    Start AI Analysis
                  </>
                )}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
