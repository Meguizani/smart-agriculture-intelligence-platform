
import booleanValid from '@turf/boolean-valid'
import area from '@turf/area'
import centroid from '@turf/centroid'
import type {
  Feature,
  FeatureCollection,
  Polygon,
  MultiPolygon,
} from 'geojson'

export interface FieldGeoData {
  area_hectares: number
  latitude: number
  longitude: number
}

type PolygonGeometry = Polygon | MultiPolygon

type PolygonFeature = Feature<PolygonGeometry>

function extractPolygons(
  geoJSON: unknown
): PolygonFeature[] {
  if (!geoJSON || typeof geoJSON !== 'object') {
    return []
  }

  const object = geoJSON as Record<string, unknown>

  if (object.type === 'FeatureCollection') {
    const collection = geoJSON as FeatureCollection

    return collection.features.filter(
      (feature): feature is PolygonFeature =>
        feature.geometry?.type === 'Polygon' ||
        feature.geometry?.type === 'MultiPolygon'
    ) as PolygonFeature[]
  }

  if (object.type === 'Feature') {
    const feature = geoJSON as Feature

    if (
      feature.geometry?.type === 'Polygon' ||
      feature.geometry?.type === 'MultiPolygon'
    ) {
      return [feature as PolygonFeature]
    }

    return []
  }

  if (
    object.type === 'Polygon' ||
    object.type === 'MultiPolygon'
  ) {
    return [
      {
        type: 'Feature',
        properties: {},
        geometry: geoJSON as PolygonGeometry,
      },
    ]
  }

  return []
}

export function validateFieldGeoJSON(
  geoJSON: unknown
): { valid: boolean; message: string } {
  try {
    const polygons = extractPolygons(geoJSON)

    if (polygons.length === 0) {
      return {
        valid: false,
        message: 'No valid polygon found in the GeoJSON.',
      }
    }

    for (const polygon of polygons) {
      if (!booleanValid(polygon)) {
        return {
          valid: false,
          message: 'The field boundary contains invalid geometry or intersecting edges.',
        }
      }

      const polygonArea = area(polygon)

      if (!Number.isFinite(polygonArea) || polygonArea <= 0) {
        return {
          valid: false,
          message: 'The field boundary must have a positive area.',
        }
      }
    }

    return {
      valid: true,
      message: 'Field boundary is valid.',
    }
  } catch (error) {
    console.error('GeoJSON validation error:', error)

    return {
      valid: false,
      message: 'Unable to validate the field boundary.',
    }
  }
}

export function calculateFieldGeoData(
  geoJSON: unknown
): FieldGeoData | null {
  try {
    const polygons = extractPolygons(geoJSON)

    if (polygons.length === 0) {
      return null
    }

    // Combine polygon areas
    const totalAreaM2 = polygons.reduce(
      (total, polygon) => total + area(polygon),
      0
    )

    if (!Number.isFinite(totalAreaM2) || totalAreaM2 <= 0) {
      return null
    }

    // Calculate the geographic center
   // Calculate the geographic center using all polygons
const polygonCollection: FeatureCollection<PolygonGeometry> = {
  type: 'FeatureCollection',
  features: polygons,
}

const center = centroid(polygonCollection)
const [longitude, latitude] = center.geometry.coordinates
    if (
      !Number.isFinite(latitude) ||
      !Number.isFinite(longitude)
    ) {
      return null
    }

    return {
      area_hectares: Number((totalAreaM2 / 10000).toFixed(4)),
      latitude,
      longitude,
    }
  } catch (error) {
    console.error('GeoJSON calculation error:', error)
    return null
  }
}
