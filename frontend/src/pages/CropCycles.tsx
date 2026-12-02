
import { useCallback, useEffect, useState } from 'react'
import {
  Plus,
  RefreshCw,
  Sprout,
  CalendarDays,
  Pencil,
  Trash2,
  AlertCircle,
  CheckCircle2,
  Leaf,
} from 'lucide-react'

import { getFarms } from '../services/farmService'
import type { Farm } from '../services/farmService'

import { getFields } from '../services/fieldService'
import type { Field } from '../services/fieldService'

import {
  getCropCycles,
  createCropCycle,
  updateCropCycle,
  deleteCropCycle,
} from '../services/cropCycleService'

import type {
  CropCycle,
  CropCycleCreate,
  CropCycleStatus,
} from '../services/cropCycleService'

const EMPTY_FORM = {
  crop_type: 'maize',
  variety: '',
  planting_date: '',
  expected_harvest_date: '',
  season_label: '',
  status: 'planned' as CropCycleStatus,
}

const statusStyles: Record<CropCycleStatus, string> = {
  planned: 'bg-blue-50 text-blue-700',
  active: 'bg-green-50 text-green-700',
  completed: 'bg-purple-50 text-purple-700',
  cancelled: 'bg-red-50 text-red-700',
}

export default function CropCycles() {
  const [farms, setFarms] = useState<Farm[]>([])
  const [fields, setFields] = useState<Field[]>([])
  const [cycles, setCycles] = useState<CropCycle[]>([])

  const [selectedFarm, setSelectedFarm] = useState('')
  const [selectedField, setSelectedField] = useState('')

  const [isLoading, setIsLoading] = useState(true)
  const [isSaving, setIsSaving] = useState(false)
  const [isModalOpen, setIsModalOpen] = useState(false)

  const [editingCycle, setEditingCycle] =
    useState<CropCycle | null>(null)

  const [form, setForm] = useState(EMPTY_FORM)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')

  const loadFarms = useCallback(async () => {
    try {
      const data = await getFarms()
      setFarms(data)

      if (data.length > 0) {
        setSelectedFarm((current) => current || data[0].id)
      } else {
        setSelectedFarm('')
        setFields([])
        setSelectedField('')
        setCycles([])
      }
    } catch (err) {
      console.error('Error loading farms:', err)
      setError('Unable to load farms.')
    }
  }, [])

  const loadFields = useCallback(async () => {
    if (!selectedFarm) {
      setFields([])
      setSelectedField('')
      setCycles([])
      return
    }

    try {
      const data = await getFields(selectedFarm)
      setFields(data)

      setSelectedField((current) =>
        data.some((field) => field.id === current)
          ? current
          : data[0]?.id ?? '',
      )
    } catch (err) {
      console.error('Error loading fields:', err)
      setError('Unable to load fields.')
    }
  }, [selectedFarm])

  const loadCycles = useCallback(async () => {
    if (!selectedField) {
      setCycles([])
      setIsLoading(false)
      return
    }

    setIsLoading(true)
    setError('')

    try {
      const data = await getCropCycles(selectedField)
      setCycles(data)
    } catch (err) {
      console.error('Error loading crop cycles:', err)
      setError('Unable to load crop cycles.')
    } finally {
      setIsLoading(false)
    }
  }, [selectedField])

  useEffect(() => {
    loadFarms()
  }, [loadFarms])

  useEffect(() => {
    loadFields()
  }, [loadFields])

  useEffect(() => {
    loadCycles()
  }, [loadCycles])

  const openCreateModal = () => {
    setEditingCycle(null)
    setForm({
      ...EMPTY_FORM,
      season_label: `${new Date().getFullYear()} Season`,
    })
    setError('')
    setIsModalOpen(true)
  }

  const openEditModal = (cycle: CropCycle) => {
    setEditingCycle(cycle)

    setForm({
      crop_type: cycle.crop_type,
      variety: cycle.variety ?? '',
      planting_date: cycle.planting_date?.slice(0, 10) ?? '',
      expected_harvest_date:
        cycle.expected_harvest_date?.slice(0, 10) ?? '',
      season_label: cycle.season_label ?? '',
      status: cycle.status,
    })

    setError('')
    setIsModalOpen(true)
  }

  const closeModal = () => {
    setIsModalOpen(false)
    setEditingCycle(null)
    setForm(EMPTY_FORM)
    setError('')
  }

  const handleSubmit = async (
    event: React.FormEvent<HTMLFormElement>,
  ) => {
    event.preventDefault()

    if (!selectedField) {
      setError('Please select an agricultural field.')
      return
    }

    if (
      form.planting_date &&
      form.expected_harvest_date &&
      form.expected_harvest_date < form.planting_date
    ) {
      setError(
        'Expected harvest date cannot be earlier than planting date.',
      )
      return
    }

    const payload: CropCycleCreate = {
      crop_type: form.crop_type.trim(),
      variety: form.variety.trim() || null,
      planting_date: form.planting_date || null,
      expected_harvest_date:
        form.expected_harvest_date || null,
      season_label: form.season_label.trim() || null,
      status: form.status,
    }

    setIsSaving(true)
    setError('')
    setSuccess('')

    try {
      if (editingCycle) {
        await updateCropCycle(editingCycle.id, payload)
        setSuccess('Crop cycle updated successfully.')
      } else {
        await createCropCycle(selectedField, payload)
        setSuccess('Crop cycle created successfully.')
      }

      closeModal()
      await loadCycles()
    } catch (err: any) {
      console.error('Error saving crop cycle:', err)

      setError(
        err.response?.data?.detail?.[0]?.msg ||
          err.response?.data?.detail ||
          'Unable to save crop cycle.',
      )
    } finally {
      setIsSaving(false)
    }
  }

  const handleDelete = async (cycle: CropCycle) => {
    const confirmed = window.confirm(
      `Are you sure you want to delete the ${cycle.crop_type} cycle?`,
    )

    if (!confirmed) return

    setError('')
    setSuccess('')

    try {
      await deleteCropCycle(cycle.id)
      setSuccess('Crop cycle deleted successfully.')
      await loadCycles()
    } catch (err) {
      console.error('Error deleting crop cycle:', err)
      setError('Unable to delete crop cycle.')
    }
  }

  const activeCycles = cycles.filter(
    (cycle) => cycle.status === 'active',
  ).length

  const completedCycles = cycles.filter(
    (cycle) => cycle.status === 'completed',
  ).length

  return (
    <div className="space-y-6">

      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">
            Crop Cycles
          </h1>
          <p className="mt-1 text-sm text-gray-500">
            Manage planting seasons and crop production cycles.
          </p>
        </div>

        <div className="flex gap-2">
          <button
            onClick={() => {
              loadFarms()
              loadFields()
              loadCycles()
            }}
            disabled={isLoading}
            className="inline-flex items-center gap-2 rounded-lg border border-gray-300 bg-white px-4 py-2.5 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50"
          >
            <RefreshCw
              size={16}
              className={isLoading ? 'animate-spin' : ''}
            />
            Refresh
          </button>

          <button
            onClick={openCreateModal}
            disabled={!selectedField}
            className="inline-flex items-center gap-2 rounded-lg bg-green-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-green-700 disabled:opacity-50"
          >
            <Plus size={18} />
            Add Crop Cycle
          </button>
        </div>
      </div>

      {error && !isModalOpen && (
        <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          <AlertCircle size={18} />
          {String(error)}
        </div>
      )}

      {success && (
        <div className="flex items-start gap-2 rounded-lg border border-green-200 bg-green-50 p-4 text-sm text-green-700">
          <CheckCircle2 size={18} />
          {success}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-gray-200 bg-white p-5">
          <p className="text-sm text-gray-500">Total Cycles</p>
          <p className="mt-2 text-2xl font-bold text-gray-900">
            {cycles.length}
          </p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5">
          <p className="text-sm text-gray-500">Active Cycles</p>
          <p className="mt-2 text-2xl font-bold text-green-600">
            {activeCycles}
          </p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5">
          <p className="text-sm text-gray-500">Completed Cycles</p>
          <p className="mt-2 text-2xl font-bold text-purple-600">
            {completedCycles}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 rounded-xl border border-gray-200 bg-white p-5 sm:grid-cols-2">
        <div>
          <label className="mb-2 block text-sm font-medium text-gray-700">
            Select Farm
          </label>
          <select
            value={selectedFarm}
            onChange={(event) => {
              setSelectedFarm(event.target.value)
              setSuccess('')
              setError('')
            }}
            className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm"
          >
            <option value="">Select a farm</option>
            {farms.map((farm) => (
              <option key={farm.id} value={farm.id}>
                {farm.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-2 block text-sm font-medium text-gray-700">
            Select Agricultural Field
          </label>
          <select
            value={selectedField}
            onChange={(event) => {
              setSelectedField(event.target.value)
              setSuccess('')
              setError('')
            }}
            disabled={!fields.length}
            className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm disabled:bg-gray-100"
          >
            <option value="">Select a field</option>
            {fields.map((field) => (
              <option key={field.id} value={field.id}>
                {field.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="rounded-xl border border-gray-200 bg-white">
        <div className="border-b border-gray-200 px-5 py-4">
          <h2 className="font-semibold text-gray-900">
            Registered Crop Cycles
          </h2>
          <p className="mt-1 text-sm text-gray-500">
            {cycles.length} cycle{cycles.length !== 1 ? 's' : ''} registered
          </p>
        </div>

        {isLoading ? (
          <div className="flex h-40 items-center justify-center">
            <RefreshCw size={24} className="animate-spin text-green-600" />
          </div>
        ) : !selectedField ? (
          <div className="p-12 text-center text-sm text-gray-500">
            Select a farm and field to view crop cycles.
          </div>
        ) : cycles.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
            <Sprout size={35} className="text-green-600" />
            <h3 className="mt-4 font-semibold text-gray-900">
              No crop cycles found
            </h3>
            <p className="mt-2 text-sm text-gray-500">
              Add a crop cycle to start tracking this field.
            </p>
            <button
              onClick={openCreateModal}
              className="mt-5 inline-flex items-center gap-2 rounded-lg bg-green-600 px-4 py-2 text-sm font-medium text-white"
            >
              <Plus size={16} />
              Add First Crop Cycle
            </button>
          </div>
        ) : (
          <div className="divide-y divide-gray-100">
            {cycles.map((cycle) => (
              <div
                key={cycle.id}
                className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-3">
                    <h3 className="font-semibold capitalize text-gray-900">
                      {cycle.crop_type}
                    </h3>
                    <span
                      className={`rounded-full px-3 py-1 text-xs font-medium capitalize ${statusStyles[cycle.status]}`}
                    >
                      {cycle.status}
                    </span>
                  </div>

                  <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2 text-sm text-gray-500">
                    <span className="inline-flex items-center gap-1.5">
                      <Leaf size={15} />
                      {cycle.variety || 'Variety not specified'}
                    </span>

                    <span className="inline-flex items-center gap-1.5">
                      <CalendarDays size={15} />
                      Planting: {cycle.planting_date?.slice(0, 10) || 'Not set'}
                    </span>

                    <span className="inline-flex items-center gap-1.5">
                      <CalendarDays size={15} />
                      Harvest: {cycle.expected_harvest_date?.slice(0, 10) || 'Not set'}
                    </span>
                  </div>

                  {cycle.season_label && (
                    <p className="mt-2 text-xs text-gray-500">
                      {cycle.season_label}
                    </p>
                  )}
                </div>

                <div className="flex shrink-0 gap-2">
                  <button
                    onClick={() => openEditModal(cycle)}
                    className="inline-flex items-center gap-2 rounded-lg border border-gray-300 px-3 py-2 text-sm text-gray-700 hover:bg-gray-50"
                  >
                    <Pencil size={15} />
                    Edit
                  </button>

                  <button
                    onClick={() => handleDelete(cycle)}
                    className="inline-flex items-center gap-2 rounded-lg border border-red-200 px-3 py-2 text-sm text-red-600 hover:bg-red-50"
                  >
                    <Trash2 size={15} />
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {isModalOpen && (
        <div className="fixed inset-0 z-[1000] flex items-center justify-center overflow-y-auto bg-black/50 p-4">
          <div className="my-auto w-full max-w-2xl rounded-xl bg-white shadow-xl">
            <div className="border-b border-gray-200 px-6 py-4">
              <h2 className="text-lg font-semibold text-gray-900">
                {editingCycle ? 'Edit Crop Cycle' : 'Add New Crop Cycle'}
              </h2>
              <p className="mt-1 text-sm text-gray-500">
                Enter the crop and planting season information.
              </p>
            </div>

            <form onSubmit={handleSubmit} className="space-y-5 p-6">
              {error && (
                <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                  {String(error)}
                </div>
              )}

              <div>
                <label className="mb-1.5 block text-sm font-medium text-gray-700">
                  Crop Type *
                </label>
                <input
                  required
                  minLength={2}
                  maxLength={80}
                  value={form.crop_type}
                  onChange={(event) =>
                    setForm({ ...form, crop_type: event.target.value })
                  }
                  placeholder="e.g. maize"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-sm font-medium text-gray-700">
                  Variety
                </label>
                <input
                  maxLength={120}
                  value={form.variety}
                  onChange={(event) =>
                    setForm({ ...form, variety: event.target.value })
                  }
                  placeholder="e.g. Local Maize"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm"
                />
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label className="mb-1.5 block text-sm font-medium text-gray-700">
                    Planting Date
                  </label>
                  <input
                    type="date"
                    value={form.planting_date}
                    onChange={(event) =>
                      setForm({ ...form, planting_date: event.target.value })
                    }
                    className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm"
                  />
                </div>

                <div>
                  <label className="mb-1.5 block text-sm font-medium text-gray-700">
                    Expected Harvest Date
                  </label>
                  <input
                    type="date"
                    min={form.planting_date || undefined}
                    value={form.expected_harvest_date}
                    onChange={(event) =>
                      setForm({
                        ...form,
                        expected_harvest_date: event.target.value,
                      })
                    }
                    className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm"
                  />
                </div>
              </div>

              <div>
                <label className="mb-1.5 block text-sm font-medium text-gray-700">
                  Season Label
                </label>
                <input
                  maxLength={80}
                  value={form.season_label}
                  onChange={(event) =>
                    setForm({ ...form, season_label: event.target.value })
                  }
                  placeholder="e.g. 2026 Season"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-sm font-medium text-gray-700">
                  Status
                </label>
                <select
                  value={form.status}
                  onChange={(event) =>
                    setForm({
                      ...form,
                      status: event.target.value as CropCycleStatus,
                    })
                  }
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm"
                >
                  <option value="planned">Planned</option>
                  <option value="active">Active</option>
                  <option value="completed">Completed</option>
                  <option value="cancelled">Cancelled</option>
                </select>
              </div>

              <div className="flex justify-end gap-3 border-t border-gray-100 pt-4">
                <button
                  type="button"
                  onClick={closeModal}
                  disabled={isSaving}
                  className="rounded-lg border border-gray-300 px-4 py-2.5 text-sm text-gray-700 hover:bg-gray-50"
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  disabled={isSaving}
                  className="rounded-lg bg-green-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-green-700 disabled:opacity-50"
                >
                  {isSaving ? 'Saving...' : editingCycle ? 'Save Changes' : 'Create Crop Cycle'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}
