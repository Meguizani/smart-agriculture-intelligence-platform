import api from './api'

export interface Farm {
  id: string
  owner_id: string
  name: string
  location: string
  description: string | null
  created_at: string
}

export interface FarmCreate {
  name: string
  location: string
  description?: string
}

// Récupérer les exploitations accessibles
export const getFarms = async (): Promise<Farm[]> => {
  const response = await api.get<Farm[]>('/api/v1/farms')
  return response.data
}

// Créer une exploitation
export const createFarm = async (data: FarmCreate): Promise<Farm> => {
  const response = await api.post<Farm>(
    '/api/v1/farms',
    data,
  )

  return response.data
}
