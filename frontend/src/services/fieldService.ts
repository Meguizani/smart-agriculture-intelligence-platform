import api from './api'

export interface Field {
  id: string
  farm_id: string
  name: string
  area_hectares: number | null
  latitude: number | null
  longitude: number | null
  boundary_geojson: Record<string, unknown> | null
  notes: string | null
  created_at: string
}

export interface FieldCreate {
  name: string
  area_hectares?: number | null
  latitude?: number | null
  longitude?: number | null
  boundary_geojson?: Record<string, unknown> | null
  notes?: string | null
}

export const getFields = async (farmId: string): Promise<Field[]> => {
  const response = await api.get<Field[]>(
    `/api/v1/farms/${farmId}/fields`,
  )
  return response.data
}

export const createField = async (
  farmId: string,
  data: FieldCreate,
): Promise<Field> => {
  const response = await api.post<Field>(
    `/api/v1/farms/${farmId}/fields`,
    data,
  )
  return response.data
}

export const updateField = async (
  fieldId: string,
  data: Partial<FieldCreate>,
): Promise<Field> => {
  const response = await api.patch<Field>(
    `/api/v1/fields/${fieldId}`,
    data,
  )
  return response.data
}

export const deleteField = async (fieldId: string): Promise<void> => {
  await api.delete(`/api/v1/fields/${fieldId}`)
}
