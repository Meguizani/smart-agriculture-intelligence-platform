import { getFarms } from './farmService'
import { getFields } from './fieldService'

export interface DashboardStats {
  totalFarms: number
  totalFields: number
  totalArea: number
  fieldsWithArea: number
}

export const getDashboardStats = async (): Promise<DashboardStats> => {
  // Récupérer les exploitations accessibles
  const farms = await getFarms()

  // Récupérer les parcelles de chaque exploitation
  const fieldsByFarm = await Promise.all(
    farms.map((farm) => getFields(farm.id)),
  )

  const fields = fieldsByFarm.flat()

  // Calculer uniquement les superficies renseignées
  const fieldsWithArea = fields.filter(
    (field) => field.area_hectares !== null,
  )

  const totalArea = fieldsWithArea.reduce(
    (total, field) => total + (field.area_hectares ?? 0),
    0,
  )

  return {
    totalFarms: farms.length,
    totalFields: fields.length,
    totalArea,
    fieldsWithArea: fieldsWithArea.length,
  }
}
