import api from './api'

export type SensorType = 'rgb' | 'multispectral' | 'unknown'

export interface DroneImage {
  id: string
  field_id: string
  filename: string
  sensor_type: SensorType
  content_type: string
  size_bytes: number
  captured_at: string | null
  uploaded_at: string
  download_url: string
  thumbnail_url: string
}

export interface DroneImageList {
  field_id: string
  total: number
  limit: number
  offset: number
  items: DroneImage[]
}

export interface ImageUploadResponse {
  id: string
  status: string
  field_id: string
  sensor_type: SensorType
  object_key: string
  size_bytes: number
  thumbnail_status: string
  thumbnail_url: string | null
  uploaded_at: string
}

export interface ImageFilters {
  fieldId: string
  sensorType?: SensorType
  limit?: number
  offset?: number
}

export const getDroneImages = async (
  filters: ImageFilters
): Promise<DroneImageList> => {
  const response = await api.get<DroneImageList>('/api/v1/images', {
    params: {
      field_id: filters.fieldId,
      sensor_type: filters.sensorType,
      limit: filters.limit ?? 20,
      offset: filters.offset ?? 0,
    },
  })

  return response.data
}

export const uploadDroneImage = async (
  fieldId: string,
  file: File,
  sensorType: SensorType = 'unknown'
): Promise<ImageUploadResponse> => {
  const formData = new FormData()

  formData.append('file', file)
  formData.append('field_id', fieldId)
  formData.append('sensor_type', sensorType)

  const response = await api.post<ImageUploadResponse>(
    '/api/v1/images/upload',
    formData
  )

  return response.data
}

export const getDroneImageBlob = async (
  imageId: string,
  thumbnail = true
): Promise<Blob> => {
  const endpoint = thumbnail
    ? `/api/v1/images/${imageId}/thumbnail`
    : `/api/v1/images/${imageId}`

  const response = await api.get<Blob>(endpoint, {
    responseType: 'blob',
  })

  return response.data
}
