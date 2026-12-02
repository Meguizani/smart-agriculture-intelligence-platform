import api from './api'

export type CropCycleStatus =
  | 'planned'
  | 'active'
  | 'completed'
  | 'cancelled'

export interface CropCycle {
  id: string
  field_id: string
  crop_type: string
  variety: string | null
  planting_date: string | null
  expected_harvest_date: string | null
  season_label: string | null
  status: CropCycleStatus
}

export interface CropCycleCreate {
  crop_type: string
  variety?: string | null
  planting_date?: string | null
  expected_harvest_date?: string | null
  season_label?: string | null
  status: CropCycleStatus
}

export type CropCycleUpdate = Partial<CropCycleCreate>

// Get all crop cycles belonging to a field
export const getCropCycles = async (
  fieldId: string,
): Promise<CropCycle[]> => {
  const response = await api.get<CropCycle[]>(
    `/api/v1/fields/${fieldId}/crop-cycles`,
  )

  return response.data
}

// Get a single crop cycle
export const getCropCycle = async (
  cycleId: string,
): Promise<CropCycle> => {
  const response = await api.get<CropCycle>(
    `/api/v1/crop-cycles/${cycleId}`,
  )

  return response.data
}

// Create a crop cycle
export const createCropCycle = async (
  fieldId: string,
  data: CropCycleCreate,
): Promise<CropCycle> => {
  const response = await api.post<CropCycle>(
    `/api/v1/fields/${fieldId}/crop-cycles`,
    data,
  )

  return response.data
}

// Update a crop cycle
export const updateCropCycle = async (
  cycleId: string,
  data: CropCycleUpdate,
): Promise<CropCycle> => {
  const response = await api.patch<CropCycle>(
    `/api/v1/crop-cycles/${cycleId}`,
    data,
  )

  return response.data
}

// Delete a crop cycle
export const deleteCropCycle = async (
  cycleId: string,
): Promise<void> => {
  await api.delete(`/api/v1/crop-cycles/${cycleId}`)
}
