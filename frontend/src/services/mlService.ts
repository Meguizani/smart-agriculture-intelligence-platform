
import api from './api'

export interface MaizeTasselAnalysis {
  analysis_id: string
  image_id: string
  field_id: string
  filename: string
  analysis_type: string
  predicted_count: number
  image_width: number
  image_height: number
  patch_count: number
  model: string
  checkpoint: string
  overlay_base64: string
  analyzed_at: string
  status: string
}

export interface AnalysisHistoryItem {
  analysis_id: string
  image_id: string
  field_id: string
  filename: string
  analysis_type: string
  predicted_count: number
  image_width: number
  image_height: number
  patch_count: number
  model: string
  checkpoint: string
  status: string
  analyzed_at: string
}

export interface AnalysisHistoryResponse {
  total: number
  offset: number
  limit: number
  items: AnalysisHistoryItem[]
}

export interface AnalysisHistoryParams {
  farm_id?: string
  field_id?: string
  offset?: number
  limit?: number
}

export const analyzeMaizeTassels = async (
  imageId: string,
): Promise<MaizeTasselAnalysis> => {
  const response = await api.post<MaizeTasselAnalysis>(
    `/api/v1/ml/images/${imageId}/maize-tassel`,
    {},
    { timeout: 180000 },
  )

  return response.data
}

export const getAnalysisHistory = async (
  params: AnalysisHistoryParams = {},
): Promise<AnalysisHistoryResponse> => {
  const response = await api.get<AnalysisHistoryResponse>(
    '/api/v1/ml/analyses',
    { params },
  )

  return response.data
}

export const getImageAnalysisHistory = async (
  imageId: string,
  offset = 0,
  limit = 20,
): Promise<AnalysisHistoryResponse> => {
  const response = await api.get<AnalysisHistoryResponse>(
    `/api/v1/ml/images/${imageId}/analyses`,
    { params: { offset, limit } },
  )

  return response.data
}

