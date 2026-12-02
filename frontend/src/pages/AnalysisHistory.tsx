
import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  AlertCircle,
  CalendarDays,
  ChevronLeft,
  ChevronRight,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  Search,
  Sprout,
  X,
} from 'lucide-react'

import {
  getAnalysisHistory,
  type AnalysisHistoryItem,
} from '../services/mlService'

import { getFarms, type Farm } from '../services/farmService'
import { getFields, type Field } from '../services/fieldService'

const PAGE_SIZE = 10

const formatDate = (value: string) => {
  const date = new Date(value)

  if (Number.isNaN(date.getTime())) return 'Unknown date'

  return date.toLocaleString()
}

const formatCount = (value: number) =>
  Number(value).toLocaleString(undefined, {
    maximumFractionDigits: 2,
  })

export default function AnalysisHistory() {
  const [analyses, setAnalyses] = useState<AnalysisHistoryItem[]>([])
  const [farms, setFarms] = useState<Farm[]>([])
  const [fields, setFields] = useState<Field[]>([])

  const [selectedFarmId, setSelectedFarmId] = useState('')
  const [selectedFieldId, setSelectedFieldId] = useState('')
  const [search, setSearch] = useState('')

  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)

  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState('')
  const [farmError, setFarmError] = useState('')

  const loadHistory = useCallback(async (refresh = false) => {
    if (refresh) {
      setRefreshing(true)
    } else {
      setLoading(true)
    }

    setError('')

    try {
      const result = await getAnalysisHistory({
        farm_id: selectedFarmId || undefined,
        field_id: selectedFieldId || undefined,
        offset,
        limit: PAGE_SIZE,
      })

      setAnalyses(result.items)
      setTotal(result.total)
    } catch {
      setError('Unable to load analysis history. Please try again.')
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [selectedFarmId, selectedFieldId, offset])

  useEffect(() => {
    const loadFarms = async () => {
      try {
        const result = await getFarms()
        setFarms(result)
      } catch {
        setFarmError('Unable to load farms.')
      }
    }

    void loadFarms()
  }, [])

  useEffect(() => {
    setSelectedFieldId('')
    setFields([])

    if (!selectedFarmId) return

    const loadFarmFields = async () => {
      try {
        const result = await getFields(selectedFarmId)
        setFields(result)
      } catch {
        setError('Unable to load fields for this farm.')
      }
    }

    void loadFarmFields()
  }, [selectedFarmId])

  useEffect(() => {
    void loadHistory()
  }, [loadHistory])

  const filteredAnalyses = analyses.filter((item) =>
    item.filename.toLowerCase().includes(search.toLowerCase()),
  )

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE))

  const resetFilters = () => {
    setSelectedFarmId('')
    setSelectedFieldId('')
    setSearch('')
    setOffset(0)
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">
            AI Analysis History
          </h1>
          <p className="mt-1 text-sm text-gray-500">
            Review and monitor previous maize tassel counting analyses.
          </p>
        </div>

        <button
          onClick={() => void loadHistory(true)}
          disabled={loading || refreshing}
          className="inline-flex items-center justify-center gap-2 rounded-lg border border-gray-200 bg-white px-4 py-2 text-sm font-medium text-gray-700 shadow-sm hover:bg-gray-50 disabled:opacity-50"
        >
          <RefreshCw
            size={16}
            className={refreshing ? 'animate-spin' : ''}
          />
          Refresh
        </button>
      </div>

      {/* Summary */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Total analyses</p>
            <Activity className="text-blue-600" size={21} />
          </div>
          <p className="mt-3 text-3xl font-bold text-gray-900">
            {total}
          </p>
          <p className="mt-1 text-xs text-gray-400">
            Saved analysis records
          </p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Current page</p>
            <Layers className="text-purple-600" size={21} />
          </div>
          <p className="mt-3 text-3xl font-bold text-gray-900">
            {analyses.length}
          </p>
          <p className="mt-1 text-xs text-gray-400">
            Records displayed
          </p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Completed analyses</p>
            <Sprout className="text-green-600" size={21} />
          </div>
          <p className="mt-3 text-3xl font-bold text-gray-900">
            {analyses.filter((item) => item.status === 'completed').length}
          </p>
          <p className="mt-1 text-xs text-gray-400">
            On the current page
          </p>
        </div>
      </div>

      {/* Filters */}
      <section className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="font-semibold text-gray-900">
            Filters
          </h2>

          <button
            onClick={resetFilters}
            className="inline-flex items-center gap-1 text-sm text-gray-500 hover:text-gray-900"
          >
            <X size={15} />
            Clear filters
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1.5 block text-sm font-medium text-gray-700">
              Farm
            </label>
            <select
              value={selectedFarmId}
              onChange={(event) => {
                setSelectedFarmId(event.target.value)
                setOffset(0)
              }}
              className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
            >
              <option value="">All farms</option>
              {farms.map((farm) => (
                <option key={farm.id} value={farm.id}>
                  {farm.name}
                </option>
              ))}
            </select>
            {farmError && (
              <p className="mt-1 text-xs text-red-600">{farmError}</p>
            )}
          </div>

          <div>
            <label className="mb-1.5 block text-sm font-medium text-gray-700">
              Field
            </label>
            <select
              value={selectedFieldId}
              onChange={(event) => {
                setSelectedFieldId(event.target.value)
                setOffset(0)
              }}
              disabled={!selectedFarmId}
              className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100 disabled:bg-gray-100"
            >
              <option value="">All fields</option>
              {fields.map((field) => (
                <option key={field.id} value={field.id}>
                  {field.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-sm font-medium text-gray-700">
              Search image
            </label>
            <div className="relative">
              <Search
                size={17}
                className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"
              />
              <input
                type="text"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search by filename..."
                className="w-full rounded-lg border border-gray-300 py-2.5 pl-10 pr-3 text-sm outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
              />
            </div>
          </div>
        </div>
      </section>

      {/* History table */}
      <section className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm">
        <div className="border-b border-gray-200 px-5 py-4">
          <h2 className="font-semibold text-gray-900">
            Analysis records
          </h2>
          <p className="mt-1 text-xs text-gray-500">
            Historical results retrieved from the SAIP database.
          </p>
        </div>

        {error && (
          <div className="m-5 flex items-center gap-2 rounded-lg bg-red-50 p-4 text-sm text-red-700">
            <AlertCircle size={18} />
            {error}
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center gap-2 py-16 text-sm text-gray-500">
            <RefreshCw size={18} className="animate-spin" />
            Loading analysis history...
          </div>
        ) : filteredAnalyses.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-5 py-16 text-center">
            <ImageIcon size={36} className="text-gray-300" />
            <h3 className="mt-3 font-semibold text-gray-800">
              No analysis records found
            </h3>
            <p className="mt-1 max-w-md text-sm text-gray-500">
              Run a maize tassel counting analysis from the Drone Gallery
              to create a record here, or change your filters.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[850px] text-left text-sm">
              <thead className="bg-gray-50 text-xs uppercase text-gray-500">
                <tr>
                  <th className="px-5 py-3 font-medium">Image</th>
                  <th className="px-5 py-3 font-medium">Predicted count</th>
                  <th className="px-5 py-3 font-medium">Model</th>
                  <th className="px-5 py-3 font-medium">Patches</th>
                  <th className="px-5 py-3 font-medium">Date</th>
                  <th className="px-5 py-3 font-medium">Status</th>
                </tr>
              </thead>

              <tbody className="divide-y divide-gray-100">
                {filteredAnalyses.map((item) => (
                  <tr
                    key={item.analysis_id}
                    className="hover:bg-gray-50"
                  >
                    <td className="px-5 py-4">
                      <div className="flex items-center gap-3">
                        <div className="rounded-lg bg-blue-50 p-2 text-blue-600">
                          <ImageIcon size={18} />
                        </div>
                        <div>
                          <p className="font-medium text-gray-900">
                            {item.filename}
                          </p>
                          <p className="text-xs text-gray-400">
                            {item.image_width} × {item.image_height}
                          </p>
                        </div>
                      </div>
                    </td>

                    <td className="px-5 py-4">
                      <span className="font-semibold text-gray-900">
                        {formatCount(item.predicted_count)}
                      </span>
                      <span className="ml-1 text-xs text-gray-400">
                        estimated
                      </span>
                    </td>

                    <td className="px-5 py-4">
                      <p className="font-medium text-gray-700">
                        {item.model}
                      </p>
                      <p className="text-xs text-gray-400">
                        {item.checkpoint}
                      </p>
                    </td>

                    <td className="px-5 py-4 text-gray-700">
                      {item.patch_count}
                    </td>

                    <td className="px-5 py-4">
                      <div className="flex items-center gap-2 text-gray-600">
                        <CalendarDays size={15} className="text-gray-400" />
                        {formatDate(item.analyzed_at)}
                      </div>
                    </td>

                    <td className="px-5 py-4">
                      <span
                        className={`rounded-full px-2.5 py-1 text-xs font-medium ${
                          item.status === 'completed'
                            ? 'bg-green-50 text-green-700'
                            : 'bg-yellow-50 text-yellow-700'
                        }`}
                      >
                        {item.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Pagination */}
        <div className="flex flex-col gap-3 border-t border-gray-200 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-xs text-gray-500">
            {total === 0
              ? 'No records'
              : `Showing ${offset + 1}–${Math.min(offset + PAGE_SIZE, total)} of ${total} records`}
          </p>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
              disabled={offset === 0 || loading}
              className="inline-flex items-center gap-1 rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ChevronLeft size={16} />
              Previous
            </button>

            <span className="px-2 text-sm text-gray-600">
              Page {currentPage} / {totalPages}
            </span>

            <button
              onClick={() => setOffset(offset + PAGE_SIZE)}
              disabled={offset + PAGE_SIZE >= total || loading}
              className="inline-flex items-center gap-1 rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Next
              <ChevronRight size={16} />
            </button>
          </div>
        </div>
      </section>
    </div>
  )
}

