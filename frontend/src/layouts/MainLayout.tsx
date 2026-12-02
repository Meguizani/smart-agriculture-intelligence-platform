import { useState } from 'react'
import { Menu, Bell, ChevronDown } from 'lucide-react'
import { Outlet, useLocation } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'
import Sidebar from '../components/common/Sidebar'

const pageTitles: Record<string, string> = {
  '/dashboard': 'Dashboard',
  '/farms': 'Farm Management',
  '/fields': 'Field Management',
  '/gallery': 'Drone Gallery',
  '/analytics': 'AI Analytics',
  '/settings': 'Settings',
  '/analysis-history': 'AI Analysis History',
}

export default function MainLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const { user } = useAuth()
  const location = useLocation()

  const title = pageTitles[location.pathname] ?? 'SAIP'

  return (
    <div className="min-h-screen bg-[#f6f8f3]">
      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="min-h-screen lg:pl-64">
        <header className="sticky top-0 z-30 flex h-20 items-center justify-between border-b border-gray-100 bg-white px-5 shadow-sm md:px-8">
          <div className="flex items-center gap-4">
            <button
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
              className="rounded-lg p-2 text-gray-600 hover:bg-gray-100 lg:hidden"
            >
              <Menu size={23} />
            </button>

            <div>
              <h1 className="text-lg font-bold text-gray-900">
                {title}
              </h1>
              <p className="hidden text-xs text-gray-500 sm:block">
                Smart Agriculture Intelligence Platform
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4">
            <button
              aria-label="Notifications"
              className="rounded-full p-2 text-gray-500 hover:bg-gray-100"
            >
              <Bell size={20} />
            </button>

            <div className="flex items-center gap-2">
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-green-100 font-bold text-green-800">
                {user?.full_name?.charAt(0).toUpperCase() ?? 'U'}
              </div>

              <div className="hidden sm:block">
                <p className="max-w-36 truncate text-sm font-semibold text-gray-800">
                  {user?.full_name}
                </p>
                <p className="text-xs capitalize text-gray-500">
                  {user?.role}
                </p>
              </div>

              <ChevronDown size={16} className="hidden text-gray-400 sm:block" />
            </div>
          </div>
        </header>

        <div className="p-5 md:p-8">
          <Outlet />
        </div>
      </div>
    </div>
  )
}
