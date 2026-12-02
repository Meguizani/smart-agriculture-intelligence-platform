import { useCallback, useEffect, useState } from 'react'
import {
  Camera,
  CloudUpload,
  RefreshCw,
  Image as ImageIcon,
  CalendarDays,
  HardDrive,
  AlertCircle,
  X,
  BrainCircuit,
  Loader2,
} from 'lucide-react'

import { getFarms, type Farm } from '../services/farmService'
import { getFields, type Field } from '../services/fieldService'
import { analyzeMaizeTassels, type MaizeTasselAnalysis } from '../services/mlService'

import {
  getDroneImages,
  getDroneImageBlob,
  uploadDroneImage,
  type DroneImage,
  type SensorType,
} from '../services/imageService'

type GalleryImage = DroneImage & {
  thumbnailObjectUrl?: string
}

const formatSize = (bytes: number) => {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

const formatDate = (date: string) =>
  new Date(date).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })

export default function DroneGallery() {
  const [farms, setFarms] = useState<Farm[]>([])
  const [fields, setFields] = useState<Field[]>([])
  const [selectedFarm, setSelectedFarm] = useState('')
  const [selectedField, setSelectedField] = useState('')
  const [images, setImages] = useState<GalleryImage[]>([])
  const [sensorFilter, setSensorFilter] = useState('all')

  const [loadingFarms, setLoadingFarms] = useState(true)
  const [loadingFields, setLoadingFields] = useState(false)
  const [loadingImages, setLoadingImages] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [analyzingImageId, setAnalyzingImageId] = useState<string | null>(null)
  const [analysisResults, setAnalysisResults] = useState<
    Record<string, MaizeTasselAnalysis>
  >({})

  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [total, setTotal] = useState(0)

  const loadFarms = useCallback(async () => {
    setLoadingFarms(true)
    setError('')

    try {
      const data = await getFarms()
      setFarms(data)

      if (data.length > 0) {
        setSelectedFarm((current) => current || data[0].id)
      }
    } catch {
      setError('Unable to load farms. Please check your connection.')
    } finally {
      setLoadingFarms(false)
    }
  }, [])

  useEffect(() => {
    void loadFarms()
  }, [loadFarms])

  useEffect(() => {
    if (!selectedFarm) {
      setFields([])
      setSelectedField('')
      return
    }

    let active = true

    const loadFields = async () => {
      setLoadingFields(true)
      setError('')

      try {
        const data = await getFields(selectedFarm)

        if (active) {
          setFields(data)
          setSelectedField(data[0]?.id ?? '')
        }
      } catch {
        if (active) {
          setFields([])
          setSelectedField('')
          setError('Unable to load fields for this farm.')
        }
      } finally {
        if (active) setLoadingFields(false)
      }
    }

    void loadFields()

    return () => {
      active = false
    }
  }, [selectedFarm])

  const loadImages = useCallback(async () => {
    if (!selectedField) {
      setImages([])
      setTotal(0)
      return
    }

    setLoadingImages(true)
    setError('')

    try {
      const result = await getDroneImages({
        fieldId: selectedField,
        sensorType:
          sensorFilter === 'all'
            ? undefined
            : (sensorFilter as SensorType),
        limit: 50,
        offset: 0,
      })

      const galleryItems = await Promise.all(
        result.items.map(async (item) => {
          try {
            const blob = await getDroneImageBlob(item.id, true)
            return {
              ...item,
              thumbnailObjectUrl: URL.createObjectURL(blob),
            }
          } catch {
            return item
          }
        }),
      )

      setImages((previous) => {
        previous.forEach((image) => {
          if (image.thumbnailObjectUrl) {
            URL.revokeObjectURL(image.thumbnailObjectUrl)
          }
        })
        return galleryItems
      })

      setTotal(result.total)
    } catch {
      setError('Unable to load images. Please try again.')
      setImages([])
      setTotal(0)
    } finally {
      setLoadingImages(false)
    }
  }, [selectedField, sensorFilter])

  useEffect(() => {
    void loadImages()
  }, [loadImages])

  useEffect(() => {
    return () => {
      images.forEach((image) => {
        if (image.thumbnailObjectUrl) {
          URL.revokeObjectURL(image.thumbnailObjectUrl)
        }
      })
    }
  }, [images])

  const handleUpload = async (
    event: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const files = Array.from(event.target.files ?? [])

    if (!selectedField || files.length === 0) return

    setUploading(true)
    setError('')
    setSuccess('')

    let uploadedCount = 0

    try {
      for (const file of files) {
        await uploadDroneImage(selectedField, file, 'rgb')
        uploadedCount += 1
      }

      setSuccess(`${uploadedCount} image(s) uploaded successfully.`)
      await loadImages()
    } catch {
      setError(
        `${uploadedCount} image(s) uploaded. An error occurred during upload.`,
      )
      await loadImages()
    } finally {
      setUploading(false)
      event.target.value = ''
    }
  }

  const handleOpenOriginal = async (imageId: string) => {
  const newWindow = window.open('', '_blank')

  if (!newWindow) {
    setError('Your browser blocked the image preview. Allow pop-ups and try again.')
    return
  }

  try {
    newWindow.document.write(
      '<p style="font-family: sans-serif; padding: 24px;">Loading image...</p>'
    )

    const blob = await getDroneImageBlob(imageId, false)
    const url = URL.createObjectURL(blob)

    newWindow.location.href = url
  } catch {
    newWindow.close()
    setError('Unable to open the original image. Please try again.')
  }
}
  const handleAnalyzeImage = async (imageId: string) => {
    setAnalyzingImageId(imageId)
    setError('')
    setSuccess('')

    try {
      const result = await analyzeMaizeTassels(imageId)

      setAnalysisResults((previous) => ({
        ...previous,
        [imageId]: result,
      }))

      setSuccess('Maize tassel analysis completed successfully.')
    } catch (err: unknown) {
      console.error('Maize tassel analysis failed:', err)

      const message =
        typeof err === 'object' &&
        err !== null &&
        'response' in err &&
        typeof err.response === 'object' &&
        err.response !== null &&
        'data' in err.response &&
        typeof err.response.data === 'object' &&
        err.response.data !== null &&
        'detail' in err.response.data
          ? String(err.response.data.detail)
          : 'Unable to analyze this image. Please try again.'

      setError(message)
    } finally {
      setAnalyzingImageId(null)
    }
  }

  const selectedFarmName =
    farms.find((farm) => farm.id === selectedFarm)?.name ?? ''

  const selectedFieldName =
    fields.find((field) => field.id === selectedField)?.name ?? ''

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Drone Gallery</h1>
          <p className="mt-1 text-sm text-gray-500">
            Manage and explore your agricultural drone imagery.
          </p>
        </div>

        <button
          onClick={() => void loadImages()}
          disabled={!selectedField || loadingImages}
          className="inline-flex items-center justify-center gap-2 rounded-lg border border-gray-200 bg-white px-4 py-2 text-sm font-medium text-gray-700 shadow-sm hover:bg-gray-50 disabled:opacity-50"
        >
          <RefreshCw size={16} className={loadingImages ? 'animate-spin' : ''} />
          Refresh Gallery
        </button>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          <AlertCircle size={18} />
          <span>{error}</span>
          <button
            onClick={() => setError('')}
            className="ml-auto"
            aria-label="Dismiss error"
          >
            <X size={16} />
          </button>
        </div>
      )}

      {success && (
        <div className="rounded-lg border border-green-200 bg-green-50 p-3 text-sm text-green-700">
          {success}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Total Images</p>
            <ImageIcon className="text-blue-600" size={21} />
          </div>
          <p className="mt-3 text-3xl font-bold text-gray-900">{total}</p>
          <p className="mt-1 text-xs text-gray-400">Images in selected field</p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Selected Farm</p>
            <Camera className="text-green-600" size={21} />
          </div>
          <p className="mt-3 truncate text-lg font-semibold text-gray-900">
            {selectedFarmName || 'No farm selected'}
          </p>
          <p className="mt-1 text-xs text-gray-400">{selectedFieldName || 'No field selected'}</p>
        </div>

        <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <p className="text-sm text-gray-500">Storage Used</p>
            <HardDrive className="text-purple-600" size={21} />
          </div>
          <p className="mt-3 text-3xl font-bold text-gray-900">
            {formatSize(images.reduce((sum, image) => sum + image.size_bytes, 0))}
          </p>
          <p className="mt-1 text-xs text-gray-400">Currently loaded images</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 rounded-xl border border-gray-200 bg-white p-5 shadow-sm md:grid-cols-2">
        <div>
          <label className="mb-2 block text-sm font-medium text-gray-700">
            Select Farm
          </label>
          <select
            value={selectedFarm}
            onChange={(event) => setSelectedFarm(event.target.value)}
            disabled={loadingFarms || farms.length === 0}
            className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
          >
            <option value="">Select a farm</option>
            {farms.map((farm) => (
              <option key={farm.id} value={farm.id}>
                {farm.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-2 block text-sm font-medium text-gray-700">
            Select Field
          </label>
          <select
            value={selectedField}
            onChange={(event) => setSelectedField(event.target.value)}
            disabled={loadingFields || fields.length === 0}
            className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
          >
            <option value="">Select a field</option>
            {fields.map((field) => (
              <option key={field.id} value={field.id}>
                {field.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="rounded-xl border-2 border-dashed border-blue-200 bg-blue-50/50 p-8 text-center">
        <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-blue-100 text-blue-600">
          <CloudUpload size={28} />
        </div>

        <h2 className="mt-4 text-lg font-semibold text-gray-900">
          Upload Drone Images
        </h2>
        <p className="mt-1 text-sm text-gray-500">
          Select JPEG, PNG or TIFF images for the selected field.
        </p>

        <label
          className={`mt-5 inline-flex cursor-pointer items-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-blue-700 ${
            !selectedField || uploading ? 'pointer-events-none opacity-50' : ''
          }`}
        >
          <CloudUpload size={17} />
          {uploading ? 'Uploading...' : 'Choose Images'}
          <input
            type="file"
            accept="image/jpeg,image/png,image/tiff"
            multiple
            className="hidden"
            disabled={!selectedField || uploading}
            onChange={handleUpload}
          />
        </label>

        {!selectedField && (
          <p className="mt-3 text-xs text-amber-700">
            Select a farm and field before uploading images.
          </p>
        )}
      </div>

      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h2 className="text-lg font-semibold text-gray-900">Image Collection</h2>
          <p className="text-sm text-gray-500">
            {total} image(s) found in this field.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="sensor-filter" className="text-sm text-gray-600">
            Sensor:
          </label>
          <select
            id="sensor-filter"
            value={sensorFilter}
            onChange={(event) => setSensorFilter(event.target.value)}
            className="rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm outline-none focus:border-blue-500"
          >
            <option value="all">All Sensors</option>
            <option value="rgb">RGB</option>
            <option value="multispectral">Multispectral</option>
            <option value="unknown">Unknown</option>
          </select>
        </div>
      </div>

      {loadingFarms || loadingFields ? (
        <div className="py-12 text-center text-sm text-gray-500">
          Loading farm and field information...
        </div>
      ) : !selectedField ? (
        <div className="rounded-xl border border-gray-200 bg-white py-16 text-center">
          <ImageIcon className="mx-auto text-gray-300" size={42} />
          <p className="mt-3 font-medium text-gray-700">No field selected</p>
          <p className="mt-1 text-sm text-gray-500">
            Select a field to explore its drone images.
          </p>
        </div>
      ) : loadingImages ? (
        <div className="py-16 text-center text-sm text-gray-500">
          Loading images...
        </div>
      ) : images.length === 0 ? (
        <div className="rounded-xl border border-gray-200 bg-white py-16 text-center">
          <ImageIcon className="mx-auto text-gray-300" size={42} />
          <p className="mt-3 font-medium text-gray-700">No images found</p>
          <p className="mt-1 text-sm text-gray-500">
            Upload drone images to start building your collection.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {images.map((image) => (
            <article
              key={image.id}
              className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm transition hover:shadow-md"
            >
              <button
                type="button"
                onClick={() => void handleOpenOriginal(image.id)}
                className="block aspect-[4/3] w-full bg-gray-100"
                title="Open original image"
              >
                {image.thumbnailObjectUrl ? (
                  <img
                    src={image.thumbnailObjectUrl}
                    alt={image.filename}
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full items-center justify-center text-gray-400">
                    <ImageIcon size={40} />
                  </div>
                )}
              </button>

              <div className="space-y-3 p-4">
                <div className="flex items-start justify-between gap-2">
                  <h3 className="truncate text-sm font-semibold text-gray-800" title={image.filename}>
                    {image.filename}
                  </h3>
                  <span className="shrink-0 rounded-full bg-blue-50 px-2 py-1 text-xs font-medium text-blue-700">
                    {image.sensor_type.toUpperCase()}
                  </span>
                </div>

                <div className="flex items-center justify-between text-xs text-gray-500">
                  <span className="flex items-center gap-1">
                    <HardDrive size={13} />
                    {formatSize(image.size_bytes)}
                  </span>
                  <span className="flex items-center gap-1">
                    <CalendarDays size={13} />
                    {formatDate(image.uploaded_at)}
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => void handleOpenOriginal(image.id)}
                  className="w-full rounded-lg border border-gray-200 px-3 py-2 text-sm font-medium text-gray-700 hover:bg-gray-50"
                >
                  View Original
                </button>

                <button
                  type="button"
                  onClick={() => void handleAnalyzeImage(image.id)}
                  disabled={analyzingImageId !== null}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-green-600 px-3 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-green-700 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {analyzingImageId === image.id ? (
                    <>
                      <Loader2 size={17} className="animate-spin" />
                      Analyzing image...
                    </>
                  ) : (
                    <>
                      <BrainCircuit size={17} />
                      Analyze with AI
                    </>
                  )}
                </button>

                {analysisResults[image.id] && (
                  <div className="space-y-3 rounded-lg border border-green-200 bg-green-50 p-3">
                    <div className="flex items-center gap-2 text-sm font-semibold text-green-800">
                      <BrainCircuit size={17} />
                      AI Analysis Results
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <div className="rounded-md bg-white p-2">
                        <p className="text-2xl font-bold text-gray-900">
                          {Math.round(analysisResults[image.id].predicted_count)}
                        </p>
                        <p className="text-xs text-gray-500">
                          Estimated tassel count
                        </p>
                      </div>

                      <div className="rounded-md bg-white p-2">
                        <p className="text-2xl font-bold text-gray-900">
                          {analysisResults[image.id].patch_count}
                        </p>
                        <p className="text-xs text-gray-500">
                          Patches analyzed
                        </p>
                      </div>
                    </div>
                    <p className="text-xs text-gray-500 italic">
                      AI-generated estimate. This value is not a manually
                      verified field count.
                    </p>

                    <div>
                      <p className="mb-2 text-xs font-semibold text-gray-700">
                        Maize Tassel Density Map
                      </p>

                      <img
                        src={`data:image/jpeg;base64,${analysisResults[image.id].overlay_base64}`}
                        alt="Maize tassel density overlay"
                        className="w-full rounded-md border border-gray-200"
                      />

                      <div className="mt-3 space-y-1">
                        <div className="h-3 w-full rounded-full bg-gradient-to-r from-black via-red-600 via-yellow-400 to-cyan-400" />

                        <div className="flex justify-between text-xs text-gray-500">
                          <span>Low relative intensity</span>
                          <span>High relative intensity</span>
                        </div>

                        <p className="text-xs italic text-gray-500">
                          Relative density visualization, normalized per image.
                          Colors do not represent absolute tassel density.
                        </p>
                      </div>
                    </div>
                    <p className="text-xs text-gray-500">
                      Image: {analysisResults[image.id].image_width} ×{' '}
                      {analysisResults[image.id].image_height}px
                    </p>
                    <p className="text-xs text-gray-500">
                      Model: {analysisResults[image.id].model}
                    </p>
                  </div>
                )}
              </div>
            </article>
          ))}
        </div>
      )}

      {total > images.length && (
        <p className="text-center text-xs text-gray-500">
          Showing {images.length} of {total} images. Pagination will be added next.
        </p>
      )}
    </div>
  )
}
