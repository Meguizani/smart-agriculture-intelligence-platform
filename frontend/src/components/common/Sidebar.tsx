
import { NavLink, useNavigate } from 'react-router-dom'
import {
  LayoutDashboard,
  Warehouse,
  Map,
  Sprout,
  Images,
  BrainCircuit,
  History,
  Settings,
  Leaf,
  LogOut,
  X,
} from 'lucide-react'
import { useAuth } from '../../context/AuthContext'


interface SidebarProps {
  isOpen: boolean
  onClose: () => void
}

const navigation = [
  { name: 'Dashboard', path: '/dashboard', icon: LayoutDashboard },
  { name: 'Farms', path: '/farms', icon: Warehouse },
  { name: 'Fields', path: '/fields', icon: Map },
  { name: 'Crop Cycles', path: '/crop-cycles', icon: Sprout },
  { name: 'Drone Gallery', path: '/gallery', icon: Images },
  { name: 'AI Analytics', path: '/analytics', icon: BrainCircuit },
  { name: 'Settings', path: '/settings', icon: Settings },
  { name: 'AI Analysis History', path: '/analysis-history', icon: History,},
]

export default function Sidebar({ isOpen, onClose }: SidebarProps) {
  const { user, logout } = useAuth()
  const navigate = useNavigate()

  const handleLogout = () => {
    logout()
    navigate('/login', { replace: true })
  }

  return (
    <>
      {isOpen && (
        <button
          aria-label="Close navigation"
          onClick={onClose}
          className="fixed inset-0 z-40 bg-black/40 lg:hidden"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col bg-[#173f2b] text-white transition-transform duration-300 lg:translate-x-0 ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-20 items-center justify-between border-b border-white/10 px-6">
          <div className="flex items-center gap-3">
            <Leaf size={27} className="text-green-300" />
            <div>
              <h1 className="text-xl font-bold">SAIP</h1>
              <p className="text-[10px] tracking-widest text-green-200">
                SMART AGRICULTURE
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            aria-label="Close menu"
            className="lg:hidden"
          >
            <X size={22} />
          </button>
        </div>

        <div className="px-4 py-7">
          <p className="mb-4 px-3 text-xs font-semibold uppercase tracking-widest text-green-300">
            Workspace
          </p>

          <nav className="space-y-2">
            {navigation.map((item) => {
              const Icon = item.icon

              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  onClick={onClose}
                  className={({ isActive }) =>
                    `flex items-center gap-3 rounded-xl px-3 py-3 text-sm transition ${
                      isActive
                        ? 'bg-green-600 text-white shadow-lg'
                        : 'text-green-100 hover:bg-white/10'
                    }`
                  }
                >
                  <Icon size={19} />
                  {item.name}
                </NavLink>
              )
            })}
          </nav>
        </div>

        <div className="mt-auto border-t border-white/10 p-4">
          <div className="mb-4 rounded-xl bg-white/10 p-3">
            <p className="truncate text-sm font-semibold">
              {user?.full_name ?? 'User'}
            </p>
            <p className="mt-1 truncate text-xs text-green-200">
              {user?.role ?? 'Member'}
            </p>
          </div>

          <button
            onClick={handleLogout}
            className="flex w-full items-center gap-3 rounded-xl px-3 py-3 text-sm text-green-100 transition hover:bg-red-500/20 hover:text-white"
          >
            <LogOut size={19} />
            Logout
          </button>
        </div>
      </aside>
    </>
  )
}
