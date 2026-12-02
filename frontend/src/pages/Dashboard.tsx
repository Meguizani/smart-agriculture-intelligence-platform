import { useEffect, useState } from 'react'
import {
  AlertCircle,
  RefreshCw,
  Sprout,
  Warehouse,
  Map,
  Ruler,
} from 'lucide-react'

import {
  getDashboardStats,
  type DashboardStats,
} from '../services/dashboardService'

export default function Dashboard() {
  const [stats, setStats] = useState<DashboardStats | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadDashboard = async () => {
    setLoading(true)
    setError('')

    try {
      const data = await getDashboardStats()
      setStats(data)
    } catch {
      setError('Impossible de récupérer les données du tableau de bord.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void loadDashboard()
  }, [])

  const cards = [
    {
      title: 'Total Farms',
      value: stats?.totalFarms ?? 0,
      description: 'Exploitations accessibles',
      icon: Warehouse,
    },
    {
      title: 'Total Fields',
      value: stats?.totalFields ?? 0,
      description: 'Parcelles enregistrées',
      icon: Map,
    },
    {
      title: 'Total Area',
      value: stats ? `${stats.totalArea.toLocaleString('fr-FR')} ha` : '—',
      description: stats
        ? `Superficie renseignée sur ${stats.fieldsWithArea} parcelles`
        : 'Superficie agricole',
      icon: Ruler,
    },
    {
      title: 'Agricultural Monitoring',
      value: 'SAIP',
      description: 'Smart Agriculture Intelligence',
      icon: Sprout,
    },
  ]

  return (
    <main className="min-h-screen bg-[#f6f8f3] p-6 md:p-10">
      <div className="mx-auto max-w-7xl">

        <header className="mb-10 flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="mb-2 text-sm font-semibold uppercase tracking-widest text-green-700">
              Smart Agriculture Intelligence Platform
            </p>

            <h1 className="text-3xl font-bold text-gray-900">
              Dashboard
            </h1>

            <p className="mt-2 text-gray-500">
              Overview of your agricultural activities.
            </p>
          </div>

          <button
            onClick={() => void loadDashboard()}
            disabled={loading}
            className="flex items-center gap-2 rounded-xl border border-gray-200 bg-white px-4 py-3 text-sm font-medium text-gray-700 transition hover:bg-gray-50 disabled:opacity-50"
          >
            <RefreshCw size={17} />
            Refresh
          </button>
        </header>

        {error && (
          <div
            role="alert"
            className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700"
          >
            <span className="flex items-center gap-2">
              <AlertCircle size={18} />
              {error}
            </span>

            <button
              onClick={() => void loadDashboard()}
              className="font-semibold underline"
            >
              Retry
            </button>
          </div>
        )}

        <section className="grid gap-5 sm:grid-cols-2 xl:grid-cols-4">
          {cards.map((card) => {
            const Icon = card.icon

            return (
              <article
                key={card.title}
                className="rounded-2xl border border-gray-100 bg-white p-6 shadow-sm"
              >
                <div className="mb-5 flex items-center justify-between">
                  <span className="text-sm font-medium text-gray-500">
                    {card.title}
                  </span>

                  <div className="rounded-xl bg-green-50 p-3 text-green-700">
                    <Icon size={22} />
                  </div>
                </div>

                <div className="text-3xl font-bold text-gray-900">
                  {loading ? '...' : card.value}
                </div>

                <p className="mt-2 text-xs text-gray-500">
                  {card.description}
                </p>
              </article>
            )
          })}
        </section>

        <section className="mt-8 rounded-2xl border border-gray-100 bg-white p-8 shadow-sm">
          <h2 className="text-lg font-bold text-gray-900">
            Agricultural overview
          </h2>

          <p className="mt-2 text-sm text-gray-500">
            Your farm and field statistics will appear here.
          </p>

          {loading && (
            <p className="mt-6 text-sm text-gray-500">
              Loading agricultural data...
            </p>
          )}

          {!loading && !error && stats?.totalFarms === 0 && (
            <p className="mt-6 rounded-xl bg-gray-50 p-5 text-sm text-gray-600">
              No farms have been registered for this account yet.
            </p>
          )}

          {!loading && !error && stats && stats.totalFarms > 0 && (
            <div className="mt-6 rounded-xl bg-green-50 p-5">
              <p className="font-medium text-green-900">
                Your agricultural data has been loaded successfully.
              </p>

              <p className="mt-2 text-sm text-green-800">
                {stats.totalFarms} farms and {stats.totalFields} fields
                are available.
              </p>
            </div>
          )}
        </section>

      </div>
    </main>
  )
}
