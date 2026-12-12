import { Link } from 'react-router-dom'
import { AlertTriangle } from 'lucide-react'

export function NotFoundPage() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-slate-50 px-4 text-center">
      <AlertTriangle className="h-12 w-12 text-amber-500" />
      <h1 className="mt-4 text-3xl font-bold text-slate-900">404 — Page Not Found</h1>
      <p className="mt-2 max-w-md text-sm text-slate-600">
        The requested clinical workspace view does not exist or has moved.
      </p>
      <Link
        to="/dashboard"
        className="mt-6 rounded-lg bg-sky-700 px-5 py-2.5 text-sm font-semibold text-white hover:bg-sky-800"
      >
        Return to Dashboard
      </Link>
    </div>
  )
}
