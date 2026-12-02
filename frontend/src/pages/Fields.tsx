
import { validateFieldGeoJSON } from '../services/geoService'
import { calculateFieldGeoData } from '../services/geoService'
import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  Plus,
  RefreshCw,
  MapPin,
  Pencil,
  Trash2,
  X,
  Sprout,
  Ruler,
  AlertCircle,
} from 'lucide-react'

import FieldsMap from '../components/maps/FieldsMap'
import FieldDrawingMap from '../components/maps/FieldDrawingMap'

import { getFarms } from '../services/farmService'
import {
  getFields,
  createField,
  updateField,
  deleteField,
} from '../services/fieldService'

import type { Field, FieldCreate } from '../services/fieldService'

interface Farm {
  id: string
  name: string
}

interface FieldForm {
  name: string
  area_hectares: string
  latitude: string
  longitude: string
  notes: string
}

const EMPTY_FORM: FieldForm = {
  name: '',
  area_hectares: '',
  latitude: '',
  longitude: '',
  notes: '',
}

export default function Fields() {
  const [farms, setFarms] = useState<Farm[]>([])
  const [fields, setFields] = useState<Field[]>([])

  const [selectedFarm, setSelectedFarm] = useState('')

  const [isLoading, setIsLoading] = useState(true)
  const [isSaving, setIsSaving] = useState(false)

  const [isModalOpen, setIsModalOpen] = useState(false)
  const [editingField, setEditingField] = useState<Field | null>(null)

  const [form, setForm] = useState<FieldForm>(EMPTY_FORM)

  const [boundaryGeoJSON, setBoundaryGeoJSON] =
    useState<Record<string, unknown> | null>(null)

  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')

  // Load farms
  const loadFarms = useCallback(async () => {
    try {
      const data = await getFarms()

      setFarms(data)

      if (data.length > 0) {
        setSelectedFarm((current) => current || data[0].id)
      } else {
        setSelectedFarm('')
        setFields([])
      }
    } catch (err) {
      console.error('Error loading farms:', err)
      setError('Unable to load farms.')
    }
  }, [])

  // Load fields for selected farm
  const loadFields = useCallback(async () => {
    if (!selectedFarm) {
      setFields([])
      setIsLoading(false)
      return
    }

    setIsLoading(true)
    setError('')

    try {
      const data = await getFields(selectedFarm)
      setFields(data)
    } catch (err) {
      console.error('Error loading fields:', err)
      setError('Unable to load fields.')
    } finally {
      setIsLoading(false)
    }
  }, [selectedFarm])

  // Load farms on component mount
  useEffect(() => {
    loadFarms()
  }, [loadFarms])

  // Reload fields when selected farm changes
  useEffect(() => {
    loadFields()
  }, [loadFields])

  // Update GeoJSON when user draws or edits a boundary
  const handleBoundaryChange = useCallback(
  (geoJSON: Record<string, unknown> | null) => {
    setBoundaryGeoJSON(geoJSON)

    if (!geoJSON) {
  setForm((current) => ({
    ...current,
    area_hectares: '',
    latitude: '',
    longitude: '',
  }))
  return
}

    const geoData = calculateFieldGeoData(geoJSON)

    if (!geoData) {
      setError('Unable to calculate the field area from this boundary.')
      return
    }

    setForm((current) => ({
      ...current,
      area_hectares: geoData.area_hectares.toString(),
      latitude: geoData.latitude.toFixed(7),
      longitude: geoData.longitude.toFixed(7),
    }))

    setError('')
  },
  []
)

  // Statistics
  const totalArea = fields.reduce(
    (total, field) => total + (field.area_hectares ?? 0),
    0
  )

  const locatedFields = fields.filter(
    (field) =>
      field.latitude !== null &&
      field.longitude !== null
  ).length

  const fieldsWithBoundaries = fields.filter(
    (field) => field.boundary_geojson !== null
  ).length

  // Open create modal
  const openCreateModal = () => {
    setEditingField(null)
    setForm(EMPTY_FORM)
    setBoundaryGeoJSON(null)
    setError('')
    setIsModalOpen(true)
  }

  // Open edit modal
  
const openEditModal = (field: Field) => {
  setEditingField(field)

  // Recalculate geographic information from the saved boundary
  const geoData = field.boundary_geojson
    ? calculateFieldGeoData(field.boundary_geojson)
    : null

  setForm({
    name: field.name,

    area_hectares:
      geoData?.area_hectares.toString() ??
      field.area_hectares?.toString() ??
      '',

    latitude:
      geoData?.latitude.toFixed(7) ??
      field.latitude?.toString() ??
      '',

    longitude:
      geoData?.longitude.toFixed(7) ??
      field.longitude?.toString() ??
      '',

    notes: field.notes ?? '',
  })

  setBoundaryGeoJSON(field.boundary_geojson)
  setError('')
  setIsModalOpen(true)
}


  // Close modal
  const closeModal = () => {
    setIsModalOpen(false)
    setEditingField(null)
    setForm(EMPTY_FORM)
    setBoundaryGeoJSON(null)
    setError('')
  }

  // Update form fields
  const handleFormChange = (
    event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>
  ) => {
    const { name, value } = event.target

    setForm((current) => ({
      ...current,
      [name]: value,
    }))
  }

  // Create or update a field
  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()

    if (!selectedFarm) {
      setError('Please select a farm.')
      return
    }

    if (form.name.trim().length < 2) {
      setError('Field name must contain at least 2 characters.')
      return
    }

    const area = form.area_hectares.trim()
      ? Number(form.area_hectares)
      : null

    const latitude = form.latitude.trim()
      ? Number(form.latitude)
      : null

    const longitude = form.longitude.trim()
      ? Number(form.longitude)
      : null

    if (area !== null && (!Number.isFinite(area) || area <= 0)) {
      setError('Area must be greater than zero.')
      return
    }

    if (
      latitude !== null &&
      (!Number.isFinite(latitude) ||
        latitude < -90 ||
        latitude > 90)
    ) {
      setError('Latitude must be between -90 and 90.')
      return
    }

    if (
      longitude !== null &&
      (!Number.isFinite(longitude) ||
        longitude < -180 ||
        longitude > 180)
    ) {
      setError('Longitude must be between -180 and 180.')
      return
    }
    // Validate the field boundary before saving
  if (boundaryGeoJSON !== null) {
    const validation = validateFieldGeoJSON(boundaryGeoJSON)

     if (!validation.valid) {
       setError(validation.message)
       return
  }
}

    setIsSaving(true)
    setError('')
    setSuccess('')

    const payload: FieldCreate = {
      name: form.name.trim(),
      area_hectares: area,
      latitude,
      longitude,
      boundary_geojson: boundaryGeoJSON,
      notes: form.notes.trim() || null,
    }

    try {
      if (editingField) {
        await updateField(editingField.id, payload)
        setSuccess('Field updated successfully.')
      } else {
        await createField(selectedFarm, payload)
        setSuccess('Field created successfully.')
      }

      closeModal()
      await loadFields()
    } catch (err) {
      console.error('Error saving field:', err)
      setError('Unable to save the field. Please try again.')
    } finally {
      setIsSaving(false)
    }
  }

  // Delete field
  const handleDelete = async (field: Field) => {
    const confirmed = window.confirm(
      `Are you sure you want to delete "${field.name}"?`
    )

    if (!confirmed) return

    setError('')
    setSuccess('')

    try {
      await deleteField(field.id)

      setSuccess('Field deleted successfully.')

      await loadFields()
    } catch (err) {
      console.error('Error deleting field:', err)

      setError(
        'Unable to delete this field. It may contain crop cycles or drone images.'
      )
    }
  }

  return (
    <div className="space-y-6">

      {/* Page header */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">
            Field Management
          </h1>

          <p className="mt-1 text-sm text-gray-500">
            Manage your agricultural fields and geographic information.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            onClick={loadFields}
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
            disabled={!selectedFarm}
            className="inline-flex items-center gap-2 rounded-lg bg-green-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-green-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Plus size={18} />
            Add Field
          </button>
        </div>
      </div>

      {/* Farm selector */}
      <div className="rounded-xl border border-gray-200 bg-white p-5">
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
          className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-green-500 focus:ring-2 focus:ring-green-100 sm:max-w-md"
        >
          <option value="">Select a farm</option>

          {farms.map((farm) => (
            <option key={farm.id} value={farm.id}>
              {farm.name}
            </option>
          ))}
        </select>

        {farms.length === 0 && (
          <p className="mt-2 text-sm text-gray-500">
            No farms available. Create a farm before adding fields.
          </p>
        )}
      </div>

      {/* Notifications */}
      {error && !isModalOpen && (
        <div className="flex items-start gap-3 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          <AlertCircle size={18} className="mt-0.5 shrink-0" />
          {error}
        </div>
      )}

      {success && (
        <div className="rounded-lg border border-green-200 bg-green-50 p-4 text-sm text-green-700">
          {success}
        </div>
      )}

      {/* Statistics */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">

        <div className="rounded-xl border border-gray-200 bg-white p-5">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-500">Total Fields</p>
              <p className="mt-2 text-2xl font-bold text-gray-900">
                {fields.length}
              </p>
            </div>

            <div className="rounded-lg bg-green-50 p-3 text-green-600">
              <Sprout size={22} />
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-500">Total Area</p>
              <p className="mt-2 text-2xl font-bold text-gray-900">
                {totalArea.toFixed(2)}
                <span className="ml-1 text-sm font-medium text-gray-500">
                  ha
                </span>
              </p>
            </div>

            <div className="rounded-lg bg-blue-50 p-3 text-blue-600">
              <Ruler size={22} />
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-500">Located Fields</p>
              <p className="mt-2 text-2xl font-bold text-gray-900">
                {locatedFields}
              </p>
            </div>

            <div className="rounded-lg bg-purple-50 p-3 text-purple-600">
              <MapPin size={22} />
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-500">Mapped Boundaries</p>
              <p className="mt-2 text-2xl font-bold text-gray-900">
                {fieldsWithBoundaries}
              </p>
            </div>

            <div className="rounded-lg bg-orange-50 p-3 text-orange-600">
              <MapPin size={22} />
            </div>
          </div>
        </div>

      </div>

      {/* Geographic overview */}
      <FieldsMap fields={fields} />

      {/* Fields list */}
      <div className="rounded-xl border border-gray-200 bg-white">

        <div className="flex flex-col gap-2 border-b border-gray-200 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="font-semibold text-gray-900">
              Agricultural Fields
            </h2>

            <p className="mt-1 text-sm text-gray-500">
              {fields.length} field{fields.length !== 1 ? 's' : ''} registered
            </p>
          </div>
        </div>

        {isLoading ? (
          <div className="flex h-40 items-center justify-center">
            <RefreshCw
              size={24}
              className="animate-spin text-green-600"
            />
          </div>
        ) : fields.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-6 py-16 text-center">
            <div className="rounded-full bg-green-50 p-4 text-green-600">
              <Sprout size={30} />
            </div>

            <h3 className="mt-4 font-semibold text-gray-900">
              No fields found
            </h3>

            <p className="mt-2 max-w-sm text-sm text-gray-500">
              Start by adding your first agricultural field to this farm.
            </p>

            {selectedFarm && (
              <button
                onClick={openCreateModal}
                className="mt-5 inline-flex items-center gap-2 rounded-lg bg-green-600 px-4 py-2 text-sm font-medium text-white hover:bg-green-700"
              >
                <Plus size={16} />
                Add First Field
              </button>
            )}
          </div>
        ) : (
          <div className="divide-y divide-gray-100">

            {fields.map((field) => (
              <div
                key={field.id}
                className="flex flex-col gap-4 p-5 transition hover:bg-gray-50 sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="min-w-0">
                  <h3 className="font-semibold text-gray-900">
                    {field.name}
                  </h3>

                  <div className="mt-2 flex flex-wrap gap-x-5 gap-y-2 text-sm text-gray-500">

                    <span className="inline-flex items-center gap-1.5">
                      <Ruler size={15} />
                      {field.area_hectares !== null
                        ? `${field.area_hectares} ha`
                        : 'Area not specified'}
                    </span>

                    <span className="inline-flex items-center gap-1.5">
                      <MapPin size={15} />
                      {field.latitude !== null &&
                      field.longitude !== null
                        ? `${field.latitude}, ${field.longitude}`
                        : 'GPS not available'}
                    </span>

                    <span className="inline-flex items-center gap-1.5">
                      <Sprout size={15} />
                      {field.boundary_geojson
                        ? 'Boundary defined'
                        : 'No boundary'}
                    </span>

                  </div>

                  {field.notes && (
                    <p className="mt-2 text-sm text-gray-500">
                      {field.notes}
                    </p>
                  )}
                </div>

                <div className="flex shrink-0 items-center gap-2">

                  <button
                    onClick={() => openEditModal(field)}
                    className="inline-flex items-center gap-2 rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm font-medium text-gray-700 hover:bg-gray-100"
                  >
                    <Pencil size={15} />
                    Edit
                  </button>

                  <button
                    onClick={() => handleDelete(field)}
                    className="inline-flex items-center gap-2 rounded-lg border border-red-200 bg-white px-3 py-2 text-sm font-medium text-red-600 hover:bg-red-50"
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

      {/* Create / Edit modal */}
      {isModalOpen && (
        <div
          className="fixed inset-0 z-[1000] flex items-center justify-center overflow-y-auto bg-black/50 p-4"
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              closeModal()
            }
          }}
        >
          <div className="my-auto w-full max-w-3xl rounded-xl bg-white shadow-xl">

            {/* Modal header */}
            <div className="flex items-center justify-between border-b border-gray-200 px-6 py-4">
              <div>
                <h2 className="text-lg font-semibold text-gray-900">
                  {editingField ? 'Edit Field' : 'Add New Field'}
                </h2>

                <p className="mt-1 text-sm text-gray-500">
                  Enter the geographic and agricultural information.
                </p>
              </div>

              <button
                onClick={closeModal}
                className="rounded-lg p-2 text-gray-400 hover:bg-gray-100 hover:text-gray-700"
                aria-label="Close modal"
              >
                <X size={20} />
              </button>
            </div>

            {/* Modal form */}
            <form onSubmit={handleSubmit} className="space-y-5 p-6">

              {error && (
                <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                  <AlertCircle size={17} className="mt-0.5 shrink-0" />
                  {error}
                </div>
              )}

              {/* Field name */}
              <div>
                <label className="mb-1.5 block text-sm font-medium text-gray-700">
                  Field Name *
                </label>

                <input
                  type="text"
                  name="name"
                  value={form.name}
                  onChange={handleFormChange}
                  placeholder="e.g. Maize Field 01"
                  required
                  minLength={2}
                  maxLength={160}
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm outline-none focus:border-green-500 focus:ring-2 focus:ring-green-100"
                />
              </div>

              {/* Area */}
              <div>
                <label className="mb-1.5 block text-sm font-medium text-gray-700">
                  Area (hectares)
                </label>

                <input
                  type="number"
                  name="area_hectares"
                  value={form.area_hectares}
                  onChange={handleFormChange}
                  placeholder="e.g. 5.5"
                  min="0.001"
                  step="any"
                  className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm outline-none focus:border-green-500 focus:ring-2 focus:ring-green-100"
                />
              </div>

              {/* GPS coordinates */}
              <div>
                <h3 className="mb-3 text-sm font-semibold text-gray-800">
                  GPS Coordinates
                </h3>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">

                  <div>
                    <label className="mb-1.5 block text-sm font-medium text-gray-700">
                      Latitude
                    </label>

                    <input
                      type="number"
                      name="latitude"
                      value={form.latitude}
                      onChange={handleFormChange}
                      placeholder="e.g. 6.1725"
                      min="-90"
                      max="90"
                      step="any"
                      className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm outline-none focus:border-green-500 focus:ring-2 focus:ring-green-100"
                    />
                  </div>

                  <div>
                    <label className="mb-1.5 block text-sm font-medium text-gray-700">
                      Longitude
                    </label>

                    <input
                      type="number"
                      name="longitude"
                      value={form.longitude}
                      onChange={handleFormChange}
                      placeholder="e.g. 1.2314"
                      min="-180"
                      max="180"
                      step="any"
                      className="w-full rounded-lg border border-gray-300 px-3 py-2.5 text-sm outline-none focus:border-green-500 focus:ring-2 focus:ring-green-100"
                    />
                  </div>

                </div>
              </div>

              {/* Field drawing map */}
              <div className="space-y-2">
                <FieldDrawingMap
                  initialGeoJSON={boundaryGeoJSON}
                  onGeoJSONChange={handleBoundaryChange}
                />

                <p className="text-xs text-gray-500">
                  Use the polygon tool to draw your field boundary.
                  You can edit the vertices or remove the polygon.
                  The geometry will be saved when you submit the form.
                </p>
              </div>

              {/* Notes */}
              <div>
                <label className="mb-1.5 block text-sm font-medium text-gray-700">
                  Notes
                </label>

                <textarea
                  name="notes"
                  value={form.notes}
                  onChange={(event) =>
                    setForm((current) => ({
                      ...current,
                      notes: event.target.value,
                    }))
                  }
                  rows={3}
                  placeholder="Additional information about this field..."
                  className="w-full resize-y rounded-lg border border-gray-300 px-3 py-2.5 text-sm outline-none focus:border-green-500 focus:ring-2 focus:ring-green-100"
                />
              </div>

              {/* Modal actions */}
              <div className="flex justify-end gap-3 border-t border-gray-100 pt-4">

                <button
                  type="button"
                  onClick={closeModal}
                  disabled={isSaving}
                  className="rounded-lg border border-gray-300 px-4 py-2.5 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50"
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  disabled={isSaving}
                  className="inline-flex items-center gap-2 rounded-lg bg-green-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-green-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isSaving && (
                    <RefreshCw
                      size={15}
                      className="animate-spin"
                    />
                  )}

                  {isSaving
                    ? 'Saving...'
                    : editingField
                      ? 'Save Changes'
                      : 'Create Field'}
                </button>

              </div>

            </form>
          </div>
        </div>
      )}

    </div>
  )
}

