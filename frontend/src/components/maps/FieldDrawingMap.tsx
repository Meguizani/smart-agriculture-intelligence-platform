
import { useEffect } from 'react'
import { MapContainer, TileLayer, useMap } from 'react-leaflet'
import L from 'leaflet'

import '@geoman-io/leaflet-geoman-free'
import '@geoman-io/leaflet-geoman-free/dist/leaflet-geoman.css'
import 'leaflet/dist/leaflet.css'

interface FieldDrawingMapProps {
  initialGeoJSON?: Record<string, unknown> | null
  onGeoJSONChange: (geoJSON: Record<string, unknown> | null) => void
}

interface GeomanEvent {
  layer: L.Layer
}

function DrawingControls({
  initialGeoJSON,
  onGeoJSONChange,
}: FieldDrawingMapProps) {
  const map = useMap()

  useEffect(() => {
    const drawnLayers = L.featureGroup().addTo(map)

    // Restore an existing boundary when editing a field
    if (initialGeoJSON) {
      try {
        const initialLayer = L.geoJSON(
        
             initialGeoJSON as unknown as GeoJSON.GeoJsonObject
             )

        initialLayer.eachLayer((layer) => {
          drawnLayers.addLayer(layer)
        })

        if (drawnLayers.getLayers().length > 0) {
          map.fitBounds(drawnLayers.getBounds(), {
            padding: [30, 30],
          })
        }
      } catch (error) {
        console.error('Invalid initial GeoJSON:', error)
      }
    }

    // Configure drawing tools
    map.pm.addControls({
      position: 'topleft',
      drawMarker: false,
      drawCircle: false,
      drawCircleMarker: false,
      drawPolyline: false,
      drawRectangle: false,
      drawPolygon: true,
      editMode: true,
      dragMode: true,
      cutPolygon: false,
      removalMode: true,
      rotateMode: false,
    })

    const updateGeoJSON = () => {
      if (drawnLayers.getLayers().length === 0) {
        onGeoJSONChange(null)
        return
      }

      const geoJSON = drawnLayers.toGeoJSON()

      onGeoJSONChange(
        geoJSON as unknown as Record<string, unknown>
      )
    }

    const handleCreate = (event: GeomanEvent) => {
      drawnLayers.addLayer(event.layer)
      updateGeoJSON()
    }

    const handleEdit = () => {
      updateGeoJSON()
    }

    const handleRemove = (event: GeomanEvent) => {
      drawnLayers.removeLayer(event.layer)
      updateGeoJSON()
    }

    map.on('pm:create', handleCreate)
    map.on('pm:edit', handleEdit)
    map.on('pm:remove', handleRemove)
    map.on('pm:dragend', handleEdit)

    return () => {
      map.off('pm:create', handleCreate)
      map.off('pm:edit', handleEdit)
      map.off('pm:remove', handleRemove)
      map.off('pm:dragend', handleEdit)

      map.pm.removeControls()
      map.removeLayer(drawnLayers)
    }
  }, [map, initialGeoJSON, onGeoJSONChange])

  return null
}

export default function FieldDrawingMap({
  initialGeoJSON = null,
  onGeoJSONChange,
}: FieldDrawingMapProps) {
  return (
    <div className="overflow-hidden rounded-xl border border-gray-200">
      <div className="border-b border-gray-200 bg-white px-4 py-3">
        <h3 className="font-semibold text-gray-900">
          Draw Field Boundary
        </h3>

        <p className="mt-1 text-sm text-gray-500">
          Select the polygon tool on the map, then click around
          your field to draw its boundary.
        </p>
      </div>

      <MapContainer
        center={[6.1725, 1.2314]}
        zoom={14}
        scrollWheelZoom
        className="h-[400px] w-full"
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />

        <DrawingControls
          initialGeoJSON={initialGeoJSON}
          onGeoJSONChange={onGeoJSONChange}
        />
      </MapContainer>
    </div>
  )
}
