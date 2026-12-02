
import { useEffect, useMemo } from 'react'
import {
  MapContainer,
  TileLayer,
  Marker,
  Popup,
  GeoJSON,
  useMap,
} from 'react-leaflet'
import L from 'leaflet'
import type { Feature, FeatureCollection, Geometry } from 'geojson'
import 'leaflet/dist/leaflet.css'

import type { Field } from '../../services/fieldService'

interface FieldsMapProps {
  fields: Field[]
}

const DEFAULT_CENTER: [number, number] = [0, 0]

// Ajustement automatique du zoom sur les parcelles disponibles

function MapBounds({ fields }: FieldsMapProps) {
  const map = useMap()

  useEffect(() => {
    const bounds = L.latLngBounds([])

    fields.forEach((field) => {
      // Include GPS coordinates
      if (
        field.latitude !== null &&
        field.longitude !== null &&
        Number.isFinite(field.latitude) &&
        Number.isFinite(field.longitude) &&
        field.latitude >= -90 &&
        field.latitude <= 90 &&
        field.longitude >= -180 &&
        field.longitude <= 180
      ) {
        bounds.extend([field.latitude, field.longitude])
      }

      // Include GeoJSON boundaries
      if (isValidGeoJSON(field.boundary_geojson)) {
        try {
          const geoLayer = L.geoJSON(
            field.boundary_geojson as unknown as GeoJSON.GeoJsonObject
          )

          const geoBounds = geoLayer.getBounds()

          if (geoBounds.isValid()) {
            bounds.extend(geoBounds)
          }
        } catch (error) {
          console.error(
            `Unable to calculate bounds for field ${field.name}:`,
            error
          )
        }
      }
    })

    if (bounds.isValid()) {
      map.fitBounds(bounds, {
        padding: [40, 40],
        maxZoom: 17,
      })
    }
  }, [fields, map])

  return null
}


// Vérifie si la géométrie GeoJSON est exploitable
function isValidGeoJSON(
  value: unknown
): value is Geometry | Feature | FeatureCollection {
  if (!value || typeof value !== 'object') return false

  const candidate = value as Record<string, unknown>

  return (
    candidate.type === 'Point' ||
    candidate.type === 'MultiPoint' ||
    candidate.type === 'LineString' ||
    candidate.type === 'MultiLineString' ||
    candidate.type === 'Polygon' ||
    candidate.type === 'MultiPolygon' ||
    candidate.type === 'GeometryCollection' ||
    candidate.type === 'Feature' ||
    candidate.type === 'FeatureCollection'
  )
}

export default function FieldsMap({ fields }: FieldsMapProps) {
  const fieldsWithCoordinates = useMemo(
    () =>
      fields.filter(
        (field) =>
          field.latitude !== null &&
          field.longitude !== null &&
          Number.isFinite(field.latitude) &&
          Number.isFinite(field.longitude) &&
          field.latitude >= -90 &&
          field.latitude <= 90 &&
          field.longitude >= -180 &&
          field.longitude <= 180
      ),
    [fields]
  )

  const hasGeoJSON = fields.some(
    (field) => isValidGeoJSON(field.boundary_geojson)
  )

  const center: [number, number] =
    fieldsWithCoordinates.length > 0
      ? [
          fieldsWithCoordinates[0].latitude!,
          fieldsWithCoordinates[0].longitude!,
        ]
      : DEFAULT_CENTER

  return (
    <div className="w-full overflow-hidden rounded-xl border border-gray-200">
      <div className="flex items-center justify-between border-b border-gray-200 bg-white px-5 py-4">
        <div>
          <h3 className="font-semibold text-gray-900">
            Field Locations
          </h3>
          <p className="text-sm text-gray-500">
            Geographic overview of your agricultural fields
          </p>
        </div>

        <span className="rounded-full bg-green-50 px-3 py-1 text-sm font-medium text-green-700">
          {fieldsWithCoordinates.length} located
        </span>
      </div>

      {fieldsWithCoordinates.length === 0 && !hasGeoJSON ? (
        <div className="flex h-[400px] flex-col items-center justify-center bg-gray-50 px-6 text-center">
          <p className="font-medium text-gray-700">
            No geographic data available
          </p>
          <p className="mt-2 max-w-md text-sm text-gray-500">
            Add GPS coordinates or a GeoJSON boundary to a field
            to display it on the map.
          </p>
        </div>
      ) : (
        <MapContainer
          center={center}
          zoom={fieldsWithCoordinates.length > 0 ? 13 : 2}
          scrollWheelZoom
          className="h-[400px] w-full"
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          <MapBounds fields={fields} />

          {fields.map((field) => {
            const position: [number, number] | null =
              field.latitude !== null &&
              field.longitude !== null &&
              Number.isFinite(field.latitude) &&
              Number.isFinite(field.longitude) &&
              field.latitude >= -90 &&
              field.latitude <= 90 &&
              field.longitude >= -180 &&
              field.longitude <= 180
                ? [field.latitude, field.longitude]
                : null

            const geoJSON = isValidGeoJSON(field.boundary_geojson)
              ? field.boundary_geojson
              : null

            return (
              <div key={field.id}>
                {geoJSON && (
                  <GeoJSON
                    data={geoJSON}
                    style={{
                      color: '#16a34a',
                      weight: 2,
                      fillColor: '#22c55e',
                      fillOpacity: 0.2,
                    }}
                    eventHandlers={{
                      click: (event) => {
                        event.target.bindPopup(
                          `<strong>${field.name.replace(/[&<>"']/g, '')}</strong><br/>Area: ${
                            field.area_hectares ?? 'N/A'
                          } ha`
                        ).openPopup()
                      },
                    }}
                  />
                )}

                {position && (
                  <Marker position={position}>
                    <Popup>
                      <div className="min-w-[150px]">
                        <strong>{field.name}</strong>
                        <p className="mt-1 text-sm">
                          Area: {field.area_hectares ?? 'N/A'} ha
                        </p>
                        <p className="text-xs text-gray-500">
                          {field.latitude}, {field.longitude}
                        </p>
                      </div>
                    </Popup>
                  </Marker>
                )}
              </div>
            )
          })}
        </MapContainer>
      )}
    </div>
  )
}
