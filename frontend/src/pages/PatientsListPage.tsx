import { FormEvent, useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { FilePlus2, Search, Upload, User } from 'lucide-react'
import { apiClient, ApiError } from '../api/client'
import type { Patient } from '../types/api'

export function PatientsListPage() {
  const [patients, setPatients] = useState<Patient[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [totalPages, setTotalPages] = useState(1)
  const [searchInput, setSearchInput] = useState('')
  const [activeQuery, setActiveQuery] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const loadPatients = useCallback(async (query: string, targetPage: number) => {
    setLoading(true)
    setError(null)
    try {
      const data = await apiClient.listPatients(query, targetPage, 15)
      setPatients(data.items)
      setTotal(data.total)
      setTotalPages(data.total_pages)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to fetch patients.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadPatients(activeQuery, page)
  }, [activeQuery, page, loadPatients])

  const handleSearch = (e: FormEvent) => {
    e.preventDefault()
    setPage(1)
    setActiveQuery(searchInput.trim())
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Patient Registry</h1>
          <p className="mt-1 text-sm text-slate-600">
            Search, inspect, update, and review Chest X-ray records ({total} total).
          </p>
        </div>
        <Link
          to="/patients/new"
          data-testid="new-patient-link"
          className="inline-flex items-center gap-2 rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-800"
        >
          <FilePlus2 className="h-4 w-4" />
          Register Patient
        </Link>
      </div>

      <form onSubmit={handleSearch} className="flex flex-col gap-3 sm:flex-row">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            data-testid="patient-search-input"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            placeholder="Search by full name or MRN..."
            className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-10 pr-4 text-sm text-slate-900 focus:border-sky-600 focus:outline-none"
          />
        </div>
        <button
          type="submit"
          data-testid="patient-search-submit"
          className="rounded-lg bg-slate-900 px-5 py-2 text-sm font-semibold text-white hover:bg-slate-800"
        >
          Search
        </button>
        {activeQuery && (
          <button
            type="button"
            onClick={() => {
              setSearchInput('')
              setActiveQuery('')
              setPage(1)
            }}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm text-slate-700 hover:bg-slate-50"
          >
            Clear
          </button>
        )}
      </form>

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          {error}
        </div>
      )}

      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        {loading ? (
          <div className="p-8 text-center text-sm text-slate-500">Loading patients...</div>
        ) : patients.length === 0 ? (
          <div className="p-10 text-center">
            <User className="mx-auto h-10 w-10 text-slate-300" />
            <p className="mt-2 text-sm font-medium text-slate-700">No patient records found</p>
            <p className="mt-1 text-xs text-slate-500">
              {activeQuery
                ? `No records matched "${activeQuery}".`
                : 'Register a synthetic or authorized patient record to get started.'}
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">MRN</th>
                  <th className="px-4 py-3">Full Name</th>
                  <th className="px-4 py-3">Date of Birth</th>
                  <th className="px-4 py-3">Sex</th>
                  <th className="px-4 py-3">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {patients.map((p) => (
                  <tr key={p.id} data-testid={`patient-row-${p.mrn}`} className="hover:bg-slate-50">
                    <td className="px-4 py-3 font-mono text-xs font-semibold text-slate-800">
                      {p.mrn}
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-900">{p.full_name}</td>
                    <td className="px-4 py-3 text-slate-600">{p.date_of_birth}</td>
                    <td className="px-4 py-3 text-slate-600">{p.sex}</td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-3 text-xs font-semibold">
                        <Link
                          to={`/patients/${p.id}`}
                          className="text-sky-700 hover:underline"
                        >
                          Details
                        </Link>
                        <Link
                          to={`/patients/${p.id}/history`}
                          className="text-indigo-700 hover:underline"
                        >
                          History
                        </Link>
                        <Link
                          to={`/upload?patientId=${p.id}`}
                          className="inline-flex items-center gap-1 text-emerald-700 hover:underline"
                        >
                          <Upload className="h-3.5 w-3.5" />
                          Upload X-ray
                        </Link>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {totalPages > 1 && (
        <div className="flex items-center justify-between text-sm text-slate-600">
          <span>
            Page {page} of {totalPages}
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 disabled:opacity-50"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => p + 1)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 disabled:opacity-50"
            >
              Next
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
