
import api from './api'

export interface DistributionItem {
  crop_type?: string
  status?: string
  sensor_type?: string
  count: number
}

export interface TimelineItem {
  month: string
  count: number
}

export interface AnalyticsOverview {
  total_farms: number
  total_fields: number
  total_area_hectares: number
  total_crop_cycles: number
  active_crop_cycles: number
  total_drone_images: number
  image_storage_bytes: number
  crop_distribution: DistributionItem[]
  cycle_status_distribution: DistributionItem[]
  sensor_distribution: DistributionItem[]
  image_timeline: TimelineItem[]
}

export const getAnalyticsOverview = async (
  farmId?: string,
  fieldId?: string
): Promise<AnalyticsOverview> => {
  const response = await api.get<AnalyticsOverview>(
    '/api/v1/analytics/overview',
    {
      params: {
        ...(farmId ? { farm_id: farmId } : {}),
        ...(fieldId ? { field_id: fieldId } : {}),
      },
    }
  )

  return response.data
}

