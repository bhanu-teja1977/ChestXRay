import { useState } from 'react'
import { Link, NavLink, Outlet, useNavigate } from 'react-router-dom'
import {
  Activity,
  BarChart3,
  Cpu,
  FilePlus2,
  GitCompare,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldAlert,
  Upload,
  UserCircle2,
  Users,
  X,
} from 'lucide-react'
import { useAuth } from '../context/useAuth'

const NAV_GROUPS = [
  {
    heading: 'Clinical Workflow',
    items: [
      { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
      { to: '/upload', label: 'Upload X-ray', icon: Upload },
      { to: '/patients', label: 'Patients', icon: Users },
      { to: '/patients/new', label: 'Register Patient', icon: FilePlus2 },
    ],
  },
  {
    heading: 'AI Models & Research',
    items: [
      { to: '/models/comparison', label: 'Model Comparison', icon: GitCompare },
      { to: '/research', label: 'Research & Statistics', icon: BarChart3 },
      { to: '/models/status', label: 'Model Status', icon: Cpu },
    ],
  },
  {
    heading: 'Account',
    items: [{ to: '/profile', label: 'Profile', icon: UserCircle2 }],
  },
]

export function Layout() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  const handleLogout = async () => {
    await logout()
    navigate('/login', { replace: true })
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <div className="border-b border-sky-900/20 bg-slate-900 px-4 py-2 text-xs text-slate-200">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 shrink-0 text-amber-400" />
            <span>
              <strong>Academic Clinical Decision Support Prototype:</strong> AI-generated predictions
              and reports are decision-support aids only and require review by a qualified
              healthcare professional.
            </span>
          </div>
        </div>
      </div>

      <div className="mx-auto flex max-w-7xl flex-col md:flex-row">
        <aside className="w-full border-b border-slate-200 bg-white md:min-h-[calc(100vh-2.25rem)] md:w-64 md:shrink-0 md:border-b-0 md:border-r">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-4">
            <Link to="/dashboard" className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-700 text-white shadow-xs">
                <Activity className="h-5 w-5" />
              </div>
              <div>
                <p className="text-sm font-bold leading-tight text-slate-900">CXR Intelligence</p>
                <p className="text-[11px] font-medium text-slate-500">Clinical Decision Support</p>
              </div>
            </Link>
            <button
              type="button"
              aria-label="Toggle menu"
              className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 md:hidden"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>

          <nav
            aria-label="Primary Navigation"
            className={`${mobileMenuOpen ? 'block' : 'hidden'} space-y-5 p-3 md:block`}
          >
            {NAV_GROUPS.map((group) => (
              <div key={group.heading} className="space-y-1">
                <p className="px-3 text-[10px] font-bold uppercase tracking-wider text-slate-400">
                  {group.heading}
                </p>
                {group.items.map(({ to, label, icon: Icon }) => (
                  <NavLink
                    key={to}
                    to={to}
                    end={to === '/patients'}
                    onClick={() => setMobileMenuOpen(false)}
                    className={({ isActive }) =>
                      `flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition ${
                        isActive
                          ? 'bg-sky-50 text-sky-800'
                          : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                      }`
                    }
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    {label}
                  </NavLink>
                ))}
              </div>
            ))}

            <div className="border-t border-slate-200 pt-4">
              {user && (
                <div className="mb-3 rounded-lg bg-slate-50 px-3 py-2">
                  <p className="truncate text-xs font-semibold text-slate-800">{user.full_name}</p>
                  <p className="truncate text-[11px] text-slate-500">{user.email}</p>
                  <span className="mt-1 inline-block rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-semibold text-sky-800">
                    {user.role}
                  </span>
                </div>
              )}
              <button
                type="button"
                data-testid="logout-button"
                onClick={handleLogout}
                className="flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium text-rose-700 transition hover:bg-rose-50"
              >
                <LogOut className="h-4 w-4" />
                Log out
              </button>
            </div>
          </nav>
        </aside>

        <main className="flex-1 p-4 md:p-8">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
