import { useNavigate } from 'react-router-dom'
import { LogOut, Shield, UserCheck } from 'lucide-react'
import { useAuth } from '../context/useAuth'

export function ProfilePage() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()

  if (!user) return null

  const handleLogout = async () => {
    await logout()
    navigate('/login', { replace: true })
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <h1 className="text-2xl font-bold text-slate-900">User Profile & Session</h1>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-4 border-b border-slate-100 pb-4">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-sky-100 text-sky-700">
            <UserCheck className="h-6 w-6" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-slate-900">{user.full_name}</h2>
            <p className="text-sm text-slate-600">{user.email}</p>
          </div>
        </div>

        <dl className="mt-4 grid grid-cols-1 gap-4 text-sm sm:grid-cols-2">
          <div>
            <dt className="text-xs font-semibold uppercase text-slate-500">Role</dt>
            <dd className="mt-1 inline-flex items-center gap-1 rounded bg-sky-50 px-2 py-0.5 font-semibold text-sky-800">
              <Shield className="h-3.5 w-3.5" />
              {user.role}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-semibold uppercase text-slate-500">Department</dt>
            <dd className="mt-1 text-slate-800">{user.department || 'Not specified'}</dd>
          </div>
          <div>
            <dt className="text-xs font-semibold uppercase text-slate-500">License Number</dt>
            <dd className="mt-1 text-slate-800">{user.license_number || 'Not specified'}</dd>
          </div>
          <div>
            <dt className="text-xs font-semibold uppercase text-slate-500">Last Login</dt>
            <dd className="mt-1 text-slate-800">
              {user.last_login_at ? new Date(user.last_login_at).toLocaleString() : 'Current session'}
            </dd>
          </div>
        </dl>

        <div className="mt-6 border-t border-slate-100 pt-4">
          <button
            type="button"
            onClick={handleLogout}
            className="inline-flex items-center gap-2 rounded-lg bg-rose-700 px-4 py-2 text-sm font-semibold text-white hover:bg-rose-800"
          >
            <LogOut className="h-4 w-4" />
            End Session (Log Out)
          </button>
        </div>
      </div>
    </div>
  )
}
