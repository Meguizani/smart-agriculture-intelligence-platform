import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { Plus, Search, Warehouse, MapPin, RefreshCw, X } from 'lucide-react'
import axios from 'axios'

import {
  createFarm,
  getFarms,
  type Farm,
  type FarmCreate,
} from '../services/farmService'

export default function Farms() {
  const [farms, setFarms] = useState<Farm[]>([])
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [showForm, setShowForm] = useState(false)
  const [error, setError] = useState('')
  const [formError, setFormError] = useState('')

  const [form, setForm] = useState<FarmCreate>({
    name: '',
    location: '',
    description: '',
  })

  const loadFarms = async () => {
    setLoading(true)
    setError('')

    try {
      const data = await getFarms()
      setFarms(data)
    } catch {
      setError('Impossible de récupérer les exploitations agricoles.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void loadFarms()
  }, [])

  const filteredFarms = useMemo(() => {
    const query = search.toLowerCase().trim()

    return farms.filter((farm) =>
      `${farm.name} ${farm.location}`.toLowerCase().includes(query),
    )
  }, [farms, search])

  const handleCreateFarm = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setSaving(true)
    setFormError('')

    try {
      await createFarm(form)
      setForm({ name: '', location: '', description: '' })
      setShowForm(false)
      await loadFarms()
    } catch (err) {
      if (axios.isAxiosError(err)) {
        const detail = err.response?.data?.detail
        setFormError(
          typeof detail === 'string'
            ? detail
            : 'Impossible de créer cette exploitation.',
        )
      } else {
        setFormError('Une erreur inattendue est survenue.')
      }
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="mx-auto max-w-7xl space-y-7">

      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-sm text-gray-500">
            Manage and monitor your agricultural properties.
          </p>
          <h2 className="mt-2 text-2xl font-bold text-gray-900">
            My Farms
          </h2>
        </div>

        <button
          onClick={() => {
            setFormError('')
            setShowForm(true)
          }}
          className="flex items-center gap-2 rounded-xl bg-[#246b45] px-5 py-3 text-sm font-semibold text-white transition hover:bg-[#194e32]"
        >
          <Plus size={19} />
          Add Farm
        </button>
      </header>

      <section className="grid gap-5 sm:grid-cols-2">
        <article className="rounded-2xl border border-gray-100 bg-white p-6 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Total Farms</p>
            <Warehouse className="text-green-700" size={23} />
          </div>
          <p className="mt-4 text-3xl font-bold text-gray-900">
            {loading ? '...' : farms.length}
          </p>
          <p className="mt-2 text-xs text-gray-500">
            Accessible agricultural properties
          </p>
        </article>

        <article className="rounded-2xl border border-gray-100 bg-white p-6 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Search Results</p>
            <Search className="text-green-700" size={23} />
          </div>
          <p className="mt-4 text-3xl font-bold text-gray-900">
            {loading ? '...' : filteredFarms.length}
          </p>
          <p className="mt-2 text-xs text-gray-500">
            Matching farms
          </p>
        </article>
      </section>

      <section className="rounded-2xl border border-gray-100 bg-white p-6 shadow-sm">

        <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
          <h3 className="text-lg font-bold text-gray-900">
            Registered Farms
          </h3>

          <button
            onClick={() => void loadFarms()}
            disabled={loading}
            className="flex items-center gap-2 rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-600 hover:bg-gray-50 disabled:opacity-50"
          >
            <RefreshCw size={16} />
            Refresh
          </button>
        </div>

        <div className="relative mb-6 max-w-md">
          <Search
            className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"
            size={18}
          />
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search by farm name or location..."
            className="w-full rounded-xl border border-gray-200 bg-gray-50 py-3 pl-10 pr-4 text-sm outline-none focus:border-green-600 focus:ring-2 focus:ring-green-100"
          />
        </div>

        {error && (
          <div role="alert" className="mb-5 rounded-xl bg-red-50 p-4 text-sm text-red-700">
            {error}
          </div>
        )}

        {loading ? (
          <p className="py-12 text-center text-sm text-gray-500">
            Loading farms...
          </p>
        ) : filteredFarms.length === 0 ? (
          <div className="py-12 text-center">
            <Warehouse className="mx-auto mb-4 text-gray-300" size={42} />
            <p className="font-semibold text-gray-700">
              {farms.length === 0
                ? 'No farms registered yet.'
                : 'No matching farms found.'}
            </p>
            <p className="mt-2 text-sm text-gray-500">
              Add a farm or change your search.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[600px] text-left">
              <thead>
                <tr className="border-b border-gray-100 text-xs uppercase tracking-wider text-gray-500">
                  <th className="px-4 py-4 font-semibold">Farm Name</th>
                  <th className="px-4 py-4 font-semibold">Location</th>
                  <th className="px-4 py-4 font-semibold">Created At</th>
                </tr>
              </thead>

              <tbody>
                {filteredFarms.map((farm) => (
                  <tr
                    key={farm.id}
                    className="border-b border-gray-50 transition hover:bg-green-50/50"
                  >
                    <td className="px-4 py-5">
                      <div className="flex items-center gap-3">
                        <div className="rounded-lg bg-green-50 p-2 text-green-700">
                          <Warehouse size={19} />
                        </div>
                        <span className="font-semibold text-gray-800">
                          {farm.name}
                        </span>
                      </div>
                    </td>

                    <td className="px-4 py-5 text-sm text-gray-600">
                      <span className="flex items-center gap-2">
                        <MapPin size={16} className="text-gray-400" />
                        {farm.location}
                      </span>
                    </td>

                    <td className="px-4 py-5 text-sm text-gray-500">
                      {new Date(farm.created_at).toLocaleDateString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {showForm && (
        <div className="fixed inset-0 z-[60] flex items-center justify-center overflow-y-auto bg-black/40 p-4">
          <div className="w-full max-w-lg rounded-2xl bg-white p-7 shadow-xl">

            <div className="mb-6 flex items-center justify-between">
              <div>
                <h3 className="text-xl font-bold text-gray-900">
                  Add New Farm
                </h3>
                <p className="mt-1 text-sm text-gray-500">
                  Enter your agricultural property details.
                </p>
              </div>

              <button
                onClick={() => setShowForm(false)}
                aria-label="Close form"
                className="rounded-lg p-2 text-gray-500 hover:bg-gray-100"
              >
                <X size={21} />
              </button>
            </div>

            <form onSubmit={handleCreateFarm} className="space-y-5">

              <div>
                <label htmlFor="farm-name" className="mb-2 block text-sm font-medium text-gray-700">
                  Farm Name
                </label>
                <input
                  id="farm-name"
                  required
                  maxLength={160}
                  value={form.name}
                  onChange={(event) =>
                    setForm({ ...form, name: event.target.value })
                  }
                  placeholder="e.g. Green Valley Farm"
                  className="w-full rounded-xl border border-gray-200 px-4 py-3 text-sm outline-none focus:border-green-600 focus:ring-2 focus:ring-green-100"
                />
              </div>

              <div>
                <label htmlFor="farm-location" className="mb-2 block text-sm font-medium text-gray-700">
                  Location
                </label>
                <input
                  id="farm-location"
                  required
                  value={form.location}
                  onChange={(event) =>
                    setForm({ ...form, location: event.target.value })
                  }
                  placeholder="City, region, country"
                  className="w-full rounded-xl border border-gray-200 px-4 py-3 text-sm outline-none focus:border-green-600 focus:ring-2 focus:ring-green-100"
                />
              </div>

              <div>
                <label htmlFor="farm-description" className="mb-2 block text-sm font-medium text-gray-700">
                  Description (optional)
                </label>
                <textarea
                  id="farm-description"
                  rows={3}
                  value={form.description ?? ''}
                  onChange={(event) =>
                    setForm({ ...form, description: event.target.value })
                  }
                  placeholder="Additional information..."
                  className="w-full resize-y rounded-xl border border-gray-200 px-4 py-3 text-sm outline-none focus:border-green-600 focus:ring-2 focus:ring-green-100"
                />
              </div>

              {formError && (
                <div role="alert" className="rounded-xl bg-red-50 p-3 text-sm text-red-700">
                  {formError}
                </div>
              )}

              <div className="flex justify-end gap-3 pt-2">
                <button
                  type="button"
                  onClick={() => setShowForm(false)}
                  className="rounded-xl border border-gray-200 px-4 py-3 text-sm font-medium text-gray-600 hover:bg-gray-50"
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  disabled={saving}
                  className="rounded-xl bg-[#246b45] px-5 py-3 text-sm font-semibold text-white hover:bg-[#194e32] disabled:opacity-50"
                >
                  {saving ? 'Saving...' : 'Create Farm'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}
