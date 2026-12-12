import { FormEvent, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, History, Save, Upload } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import { PredictionStatusBadge, ReviewStatusBadge } from '../components/StatusBadge'
import type { Patient, PatientHistory, PatientSex } from '../types/api'

export function PatientDetailsPage() {
  const { id } = useParams<{ id: string }>()
  const [patient, setPatient] = useState<Patient | null>(null)
  const [history, setHistory] = useState<PatientHistory | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [fullName, setFullName] = useState('')
  const [sex, setSex] = useState<PatientSex>('U')
  const [contactPhone, setContactPhone] = useState('')
  const [contactEmail, setContactEmail] = useState('')
  const [clinicalNotes, setClinicalNotes] = useState('')
  const [saving, setSaving] = useState(false)
  const [saveMessage, setSaveMessage] = useState<string | null>(null)

  useEffect(() => {
    if (!id) return
    let active = true
    setLoading(true)
    Promise.all([apiClient.getPatient(id), apiClient.getPatientHistory(id)])
      .then(([p, hist]) => {
        if (!active) return
        setPatient(p)
        setHistory(hist)
        setFullName(p.full_name)
        setSex(p.sex)
        setContactPhone(p.contact_phone || '')
        setContactEmail(p.contact_email || '')
        setClinicalNotes(p.clinical_notes || '')
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof ApiError ? err.message : 'Unable to load patient details.')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [id])

  const handleUpdate = async (e: FormEvent) => {
    e.preventDefault()
    if (!id) return
    setSaving(true)
    setSaveMessage(null)
    setError(null)
    try {
      const updated = await apiClient.updatePatient(id, {
        full_name: fullName.trim(),
        sex,
        contact_phone: contactPhone.trim() || null,
        contact_email: contactEmail.trim() || null,
        clinical_notes: clinicalNotes.trim() || null,
      })
      setPatient(updated)
      setSaveMessage('Patient details updated.')
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to update patient details.')
    } finally {
      setSaving(false)
    }
  }

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
        Loading patient details...
      </div>
    )
  }

  if (error && !patient) {
    return (
      <div className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        {error}
      </div>
    )
  }

  if (!patient) return null

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <Link
            to="/patients"
            className="inline-flex items-center gap-1 text-sm font-medium text-slate-600 hover:text-slate-900"
          >
            <ArrowLeft className="h-4 w-4" />
            Patients
          </Link>
        </div>
        <div className="flex flex-wrap gap-3">
          <Link
            to={`/patients/${patient.id}/history`}
            data-testid="view-patient-history-link"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <History className="h-4 w-4" />
            Full History ({history?.total_xrays || 0})
          </Link>
          <Link
            to={`/upload?patientId=${patient.id}`}
            data-testid="patient-upload-xray-link"
            className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-800"
          >
            <Upload className="h-4 w-4" />
            Upload Chest X-ray
          </Link>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-2">
          <div className="mb-4 border-b border-slate-100 pb-3">
            <p className="font-mono text-xs font-semibold text-sky-700">MRN: {patient.mrn}</p>
            <h1 data-testid="patient-details-name" className="text-xl font-bold text-slate-900">
              {patient.full_name}
            </h1>
            <p className="text-xs text-slate-500">DOB: {patient.date_of_birth}</p>
          </div>

          {error && (
            <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
              {error}
            </div>
          )}
          {saveMessage && (
            <div className="mb-4 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">
              {saveMessage}
            </div>
          )}

          <form onSubmit={handleUpdate} className="space-y-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Full Name</label>
                <input
                  type="text"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Sex</label>
                <select
                  value={sex}
                  onChange={(e) => setSex(e.target.value as PatientSex)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
                >
                  <option value="U">Unspecified (U)</option>
                  <option value="F">Female (F)</option>
                  <option value="M">Male (M)</option>
                  <option value="O">Other (O)</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Contact Phone
                </label>
                <input
                  type="text"
                  value={contactPhone}
                  onChange={(e) => setContactPhone(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Contact Email
                </label>
                <input
                  type="email"
                  value={contactEmail}
                  onChange={(e) => setContactEmail(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">Clinical Notes</label>
              <textarea
                rows={3}
                value={clinicalNotes}
                onChange={(e) => setClinicalNotes(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
            >
              <Save className="h-4 w-4" />
              {saving ? 'Saving...' : 'Update Permitted Details'}
            </button>
          </form>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-semibold text-slate-900">Recent Examinations</h2>
          {!history || history.entries.length === 0 ? (
            <p className="mt-3 text-sm text-slate-500">
              No chest X-ray examinations recorded for this patient yet.
            </p>
          ) : (
            <div className="mt-4 space-y-3">
              {history.entries.slice(0, 5).map((entry) => {
                const pred = entry.predictions[0]
                const rep = entry.reports[0]
                return (
                  <div
                    key={entry.xray_image.id}
                    className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
                  >
                    <p className="font-semibold text-slate-800">
                      {entry.xray_image.original_filename}
                    </p>
                    <p className="text-slate-500">
                      {entry.xray_image.file_format} · {entry.xray_image.width}x
                      {entry.xray_image.height}
                    </p>
                    <div className="mt-2 flex flex-wrap items-center gap-2">
                      {pred && <PredictionStatusBadge status={pred.status} />}
                      {rep && <ReviewStatusBadge status={rep.review_status} />}
                    </div>
                    <div className="mt-2 flex gap-3">
                      {pred && (
                        <Link
                          to={`/predictions/${pred.id}`}
                          className="font-semibold text-sky-700 hover:underline"
                        >
                          View Prediction
                        </Link>
                      )}
                      {rep && (
                        <Link
                          to={`/reports/${rep.id}`}
                          className="font-semibold text-indigo-700 hover:underline"
                        >
                          View Report
                        </Link>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
