import { FormEvent, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ArrowLeft, Save } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import type { PatientSex } from '../types/api'

export function PatientRegisterPage() {
  const navigate = useNavigate()
  const [mrn, setMrn] = useState('')
  const [fullName, setFullName] = useState('')
  const [dob, setDob] = useState('')
  const [sex, setSex] = useState<PatientSex>('U')
  const [contactPhone, setContactPhone] = useState('')
  const [contactEmail, setContactEmail] = useState('')
  const [clinicalNotes, setClinicalNotes] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    if (!mrn.trim() || !/^[A-Za-z0-9\-_]{2,64}$/.test(mrn.trim())) {
      setError('MRN must be 2–64 alphanumeric characters (hyphens/underscores allowed).')
      return
    }
    if (fullName.trim().length < 2) {
      setError('Full name must be at least 2 characters.')
      return
    }
    if (!dob) {
      setError('Date of birth is required.')
      return
    }

    setSubmitting(true)
    try {
      const patient = await apiClient.createPatient({
        mrn: mrn.trim(),
        full_name: fullName.trim(),
        date_of_birth: dob,
        sex,
        contact_phone: contactPhone.trim() || undefined,
        contact_email: contactEmail.trim() || undefined,
        clinical_notes: clinicalNotes.trim() || undefined,
      })
      navigate(`/patients/${patient.id}`)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to register patient.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <div className="flex items-center gap-3">
        <Link
          to="/patients"
          className="inline-flex items-center gap-1 text-sm font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Patients
        </Link>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h1 className="text-xl font-bold text-slate-900">Register Patient Record</h1>
        <p className="mt-1 text-xs text-slate-500">
          Use synthetic patient identifiers in testing environments. Never enter unauthorized PHI.
        </p>

        {error && (
          <div
            role="alert"
            className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
          >
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} noValidate className="mt-5 space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="patient-mrn" className="mb-1 block text-sm font-medium text-slate-700">
                MRN *
              </label>
              <input
                id="patient-mrn"
                data-testid="patient-mrn"
                type="text"
                value={mrn}
                onChange={(e) => setMrn(e.target.value)}
                placeholder="SYN-2026-001"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="patient-sex" className="mb-1 block text-sm font-medium text-slate-700">
                Sex *
              </label>
              <select
                id="patient-sex"
                data-testid="patient-sex"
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
              <label
                htmlFor="patient-full-name"
                className="mb-1 block text-sm font-medium text-slate-700"
              >
                Full Name *
              </label>
              <input
                id="patient-full-name"
                data-testid="patient-full-name"
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Synthetic Patient One"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="patient-dob" className="mb-1 block text-sm font-medium text-slate-700">
                Date of Birth *
              </label>
              <input
                id="patient-dob"
                data-testid="patient-dob"
                type="date"
                value={dob}
                onChange={(e) => setDob(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="patient-phone"
                className="mb-1 block text-sm font-medium text-slate-700"
              >
                Contact Phone
              </label>
              <input
                id="patient-phone"
                data-testid="patient-phone"
                type="text"
                value={contactPhone}
                onChange={(e) => setContactPhone(e.target.value)}
                placeholder="+1-555-0100"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="patient-email"
                className="mb-1 block text-sm font-medium text-slate-700"
              >
                Contact Email
              </label>
              <input
                id="patient-email"
                data-testid="patient-email"
                type="email"
                value={contactEmail}
                onChange={(e) => setContactEmail(e.target.value)}
                placeholder="patient@example.invalid"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="patient-notes"
              className="mb-1 block text-sm font-medium text-slate-700"
            >
              Clinical Notes
            </label>
            <textarea
              id="patient-notes"
              data-testid="patient-notes"
              rows={3}
              value={clinicalNotes}
              onChange={(e) => setClinicalNotes(e.target.value)}
              placeholder="Relevant clinical context or study request notes..."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-600 focus:outline-none"
            />
          </div>

          <div className="flex justify-end gap-3 pt-2">
            <Link
              to="/patients"
              className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </Link>
            <button
              type="submit"
              data-testid="patient-register-submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-5 py-2 text-sm font-semibold text-white hover:bg-sky-800 disabled:opacity-60"
            >
              <Save className="h-4 w-4" />
              {submitting ? 'Registering...' : 'Register Patient'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
